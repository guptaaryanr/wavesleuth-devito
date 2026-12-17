// Included by cuda.cu inside its private namespace. Share the same stream,
// allocation, validation, spatial stencil and sparse arithmetic as one shot.
using detail::Inclusion;
using detail::Scores;
using detail::Terms;

template<class T>
__global__ void build_models(T* mass, const Inclusion<T>* circles, const T* xs, const T* zs,
                             size_t nz, size_t count, size_t total, T background) {
    const auto i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const auto c = circles[i / count];
    const size_t local = i % count;
    const T dx = xs[local / nz] - c.x, dz = zs[local % nz] - c.z;
    // A contraction here can move an entire node across the circle boundary
    // even in builds that deliberately allow FMA in the wave update.
    const T distance = product_rn(dx, dx) + product_rn(dz, dz);
    mass[i] = distance <= c.r2 ? c.mass : background;
}

template<int Order, class T>
__global__ void step_jobs(Parameters<T> p, const T* current, T* old, size_t gathers, size_t first) {
    const auto job = first + blockIdx.z;
    const auto nodes = p.nx * p.nz;
    p.mass += (job / gathers) * nodes;
    advance_tile<Order, T, false, false>(p, current + job*nodes, old + job*nodes, nullptr);
}

template<class T>
__global__ void record_jobs(Parameters<T> p, T* current, const Stencil<T>* sources, size_t kicks,
                            const Stencil<T>* receivers, size_t nr, const T* wavelet, size_t nt,
                            size_t t, size_t gathers, size_t first, T* data) {
    const auto job = first + blockIdx.x;
    const auto nodes = p.nx * p.nz;
    p.mass += (job / gathers) * nodes;
    T* field = current + job*nodes;
    if (!threadIdx.x) add_sources(p, field, sources + job % gathers, kicks, wavelet, t);
    __syncthreads();
    for (size_t r = threadIdx.x; r < nr; r += blockDim.x)
        interpolate(p, field, receivers, r, data + (job*nt + t)*nr);
}

constexpr unsigned lanes = 128;

template<class T>
__global__ void score_jobs(detail::Objective<T> objective, const T* data, size_t size, Scores* scores) {
    __shared__ Terms sums[lanes];
    const auto lane = threadIdx.x;
    Terms local{};
    const T* trace = data + size_t(blockIdx.x)*size;
    for (size_t channel = lane; channel < objective.channels; channel += lanes)
        local.combine(objective.channel(trace, channel));
    sums[lane] = local;
    for (unsigned offset = lanes/2; offset; offset /= 2) {
        __syncthreads();
        if (lane < offset) sums[lane].combine(sums[lane + offset]);
    }
    if (!lane) scores[blockIdx.x] = sums[0].scores();
}

template<class T>
struct BatchStorage {
    Storage<T> fields;
    Buffer<T> xs, zs, observed, background;
    Buffer<Inclusion<T>> parameters;
    Buffer<Scores> scores;
    Event events[6];
};

template<class T>
class GpuEnsemble final : public detail::Ensemble<T> {
    int id_{};
    std::unique_ptr<BatchStorage<T>> storage_;
    Parameters<T> p_;
    detail::Objective<T> objective_;
    T background_mass_;
    size_t nodes_, gathers_, trace_size_, kicks_;
    int order_;

public:
    explicit GpuEnsemble(const detail::Survey<T>& survey)
        : background_mass_(survey.background_mass), nodes_(survey.count), gathers_(survey.gathers),
          trace_size_(survey.trace_size), kicks_(gathers_ == 1 ? survey.sources.size() : 1),
          order_(survey.scheme.space_order) {
        check(cudaGetDevice(&id_), "select population device");
        storage_ = std::make_unique<BatchStorage<T>>();
        auto& d = *storage_;
        auto& b = d.fields;
        const auto size = survey.capacity;
        b.mass.allocate(size * nodes_);
        b.a.allocate(size * gathers_ * nodes_);
        b.b.allocate(size * gathers_ * nodes_);
        b.traces.allocate(size * trace_size_);
        b.error.allocate(1);
        d.parameters.allocate(size);
        d.scores.allocate(size);

        Pending upload{b.stream.handle};
        auto fixed = [&](auto& buffer, const auto& input) {
            buffer.allocate(input.size());
            if (!input.empty()) buffer.upload(input, upload.stream);
        };
        fixed(d.xs, survey.x);
        fixed(d.zs, survey.z);
        fixed(b.damping, survey.damping);
        fixed(b.sources, survey.sources);
        fixed(b.receivers, survey.receivers);
        fixed(b.wavelet, survey.wavelet);
        fixed(d.observed, survey.observed);
        fixed(d.background, survey.background);
        b.traces.clear(upload.stream);  // both endpoint rows stay zero on reuse
        upload.finish();

        p_ = {d.xs.size, d.zs.size, survey.ix2, survey.iz2, survey.k2, T(survey.scheme.dt),
              survey.scheme.boundary == Boundary::dirichlet, b.mass.data, b.damping.data, b.error.data};
        objective_ = {d.observed.data, d.background.data, survey.options.begin, survey.options.end,
                      survey.nt, survey.nr, gathers_ * survey.nr, survey.options.normalize};
    }

    ~GpuEnsemble() override {
        int previous{};
        const bool restore = cudaGetDevice(&previous) == cudaSuccess && previous != id_;
        if (restore) cudaSetDevice(id_);
        storage_.reset();
        if (restore) cudaSetDevice(previous);
    }

    void run(std::span<const Inclusion<T>> models, std::span<Scores> scores,
             std::span<const detail::Selection> selected, std::span<T> traces, BatchStats& stats) override {
        SelectDevice select(id_);
        auto& d = *storage_;
        auto& b = d.fields;
        const auto s = b.stream.handle;
        auto mark = [&](int i) { check(cudaEventRecord(d.events[i].value, s), "mark population stream"); };
        const auto n = models.size(), jobs = n * gathers_;
        const size_t nt = objective_.nt;
        int bad{};
        Pending work{s};
        mark(0);
        d.parameters.upload(models, s);
        mark(1);
        T *curr = b.a.data, *old = b.b.data;
        b.error.clear(s);
        for (auto ptr : {curr, old})
            check(cudaMemsetAsync(ptr, 0, jobs*nodes_*sizeof(T), s), "reset active population");
        build_models<<<(n*nodes_+255)/256, 256, 0, s>>>(b.mass.data, d.parameters.data,
            d.xs.data, d.zs.data, p_.nz, nodes_, n*nodes_, background_mass_);
        check(cudaGetLastError(), "build population");
        mark(2);
        const dim3 block(32, 8);
        const auto step = order_ == 2 ? step_jobs<2,T> : step_jobs<4,T>;
        for (size_t first = 0; first < jobs; first += 65535) {
            const auto active = std::min<size_t>(jobs-first, 65535);
            const dim3 grid((p_.nz + 31)/32, std::min<size_t>((p_.nx + 7)/8, 65535), active);
            for (size_t t = 1; t+1 < nt; ++t) {
                step<<<grid, block, 0, s>>>(p_, curr, old, gathers_, first);
                check(cudaGetLastError(), "launch population stencil");
                std::swap(old, curr);
                record_jobs<<<active, lanes, 0, s>>>(p_, curr, b.sources.data, kicks_,
                    b.receivers.data, objective_.nr, b.wavelet.data, nt, t, gathers_, first, b.traces.data);
                check(cudaGetLastError(), "record population");
            }
        }
        mark(3);
        score_jobs<<<n, lanes, 0, s>>>(objective_, b.traces.data, trace_size_, d.scores.data);
        check(cudaGetLastError(), "reduce population objectives");
        mark(4);
        d.scores.download(scores, s);
        b.error.download({&bad, 1}, s);
        for (auto [local, destination] : selected)
            check(cudaMemcpyAsync(traces.data() + destination*trace_size_, b.traces.data + local*trace_size_,
                                  trace_size_*sizeof(T), cudaMemcpyDeviceToHost, s), "extract selected traces");
        mark(5);
        work.finish();
        if (bad) throw std::overflow_error("Nonfinite population wavefield or trace");
        auto ms = [&](int i) {
            float elapsed{};
            check(cudaEventElapsedTime(&elapsed, d.events[i].value, d.events[i+1].value), "time population");
            return elapsed;
        };
        stats.transfer_ms += ms(0) + ms(4);
        stats.model_ms += ms(1);
        stats.propagation_ms += ms(2);
        stats.objective_ms += ms(3);
        stats.h2d += models.size_bytes();
        stats.d2h += scores.size_bytes() + sizeof(bad) + selected.size()*trace_size_*sizeof(T);
    }
};
