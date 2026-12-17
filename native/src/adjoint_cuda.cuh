// Included in cuda.cu's private namespace. The existing acquisition, stream
// and two rolling planes stay resident throughout a call.
template<int Order, class T>
__global__ void incident_step(Parameters<T> p, const T* before, const T* now, T* after) {
    advance_tile<Order, T, false, false>(p, now, after, nullptr, before);
}

// Both the tangent and the scaled cotangent use the homogeneous stencil.
// The incident triple is post-injection. Its oldest plane (Jv) or newest
// plane (J^T w) has just reached its last use and becomes scratch for H.
template<int Order, class T>
__global__ void dual_step(Parameters<T> p, const T* now, T* old,
                          const T* a, const T* b, const T* c, T* h) {
    advance_tile<Order, T, false, false>(p, now, old, nullptr);
    const auto z = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (z >= p.nz) return;
    for (size_t x = size_t(blockIdx.y)*blockDim.y + threadIdx.y; x < p.nx;
         x += size_t(blockDim.y)*gridDim.y) {
        const auto i = x*p.nz + z;
        h[i] = (b[i]-a[i]) - (c[i]-b[i]);
    }
}

// A single writer preserves addition order at coincident source and receiver
// nodes. Correct H for the source's 1/m factor outside the damped step.
template<class T>
__global__ void dual_loads(Parameters<T> p, T* h, const Stencil<T>* sources, size_t count,
                           const T* wavelet, size_t t, T* lambda, const Stencil<T>* rec,
                           size_t nr, const T* input, const T* prediction, const T* weights) {
    const T load = p.k2 * wavelet[t];
    for (size_t s = 0; s < count; ++s) {
        for (size_t j = 0; j < 4; ++j) {
            const auto i = sources[s].indices[j];
            if (p.fixed(i/p.nz, i%p.nz) || p.damping[i] == T{}) continue;
            const T kick = load * sources[s].weights[j] / p.mass[i];
            h[i] -= p.k*p.damping[i] * (kick/p.mass[i]);
        }
    }
    for (size_t r = 0; r < nr; ++r) {
        T seed = input[r];
        if (prediction) {
            const double weight = weights ? weights[r] : 1;
            seed = T(weight * (weight * double(prediction[r] - seed)));
        }
        for (size_t j = 0; j < 4; ++j) {
            const auto i = rec[r].indices[j];
            if (!p.fixed(i/p.nz, i%p.nz))
                lambda[i] += rec[r].weights[j] * seed / (p.mass[i] + p.k*p.damping[i]);
        }
    }
}

template<class T>
__global__ void interact(Parameters<T> p, const T* h, T* field, const T* direction,
                         T* gradient, T* total) {
    const auto i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= p.nx*p.nz) return;
    if (gradient) {
        gradient[i] += h[i]*field[i];
        if (total) total[i] += gradient[i];
    } else {
        field[i] += h[i]*direction[i] / (p.mass[i] + p.k*p.damping[i]);
        p.validate(field[i]);
    }
}

template<class T>
void Workspace<T>::differentiate(const FieldRequest<T>& request, FieldResult<T>& result) {
    if (request.options.storage != wavesleuth::Storage::full)
        throw std::invalid_argument("CUDA derivatives require full storage");
    if (request.action == FieldAction::predict) {
        ForwardResult<T> forward;
        forward.traces = std::move(result.traces);
        run(request.mass, forward);
        result.traces = std::move(forward.traces);
        return;
    }
    SelectDevice select(id_);
    auto& b = *buffers_;
    const auto stream = b.stream.handle;
    const size_t n = b.mass.size, nt = b.wavelet.size, nr = b.receivers.size;
    const auto action = request.action;
    const bool reverse = action != FieldAction::jvp;
    const bool loss = action == FieldAction::loss_gradient;
    const size_t levels = reverse ? nt : 3;
    const size_t gradient_planes = reverse ? (gathers_ > 1 ? 2 : 1) : 0;

    // Count only additional payload. Input and optional weights stay on the
    // device for all shots, but the incident history is reused across shots.
    size_t bytes = 0;
    auto charge = [&](size_t length, size_t copies = 1) {
        if (length && copies > (SIZE_MAX-bytes)/sizeof(T)/length)
            throw std::overflow_error("CUDA derivative workspace size overflow");
        bytes += length * copies * sizeof(T);
    };
    charge(n, levels);
    result.stats.history_bytes = reverse ? bytes : 0;
    charge(n, gradient_planes);
    charge(request.input.size());
    charge(request.weights.size());
    result.stats.workspace_bytes = bytes;
    if (request.options.memory_bytes && bytes > request.options.memory_bytes)
        throw std::invalid_argument("Memory limit cannot fit one CUDA shot workspace");

    Buffer<T> states, input, weights, gradient, total;
    states.allocate(n*levels);
    input.allocate(request.input.size());
    weights.allocate(request.weights.size());
    if (reverse) gradient.allocate(n);
    if (gradient_planes == 2) total.allocate(n);
    int bad{};
    Pending work{stream};
    b.mass.upload(request.mass, stream);
    input.upload(request.input, stream);
    if (weights.size) weights.upload(request.weights, stream);
    if (total.size) total.clear(stream);
    if (action != FieldAction::vjp) b.traces.clear(stream);
    b.error.clear(stream);
    const dim3 block(32, 8);
    const dim3 grid((p_.nz+31)/32, std::min<size_t>(65535, (p_.nx+7)/8));
    const auto incident = order_ == 2 ? incident_step<2,T> : incident_step<4,T>;
    const auto dual = order_ == 2 ? dual_step<2,T> : dual_step<4,T>;
    for (size_t shot = 0; shot < gathers_; ++shot) {
        const auto* sources = b.sources.data + shot;
        const size_t count = gathers_ == 1 ? b.sources.size : 1;
        b.a.clear(stream);
        b.b.clear(stream);
        T *old = b.a.data, *now = b.b.data;
        if (reverse) gradient.clear(stream);
        if (p_.wall) states.clear(stream);
        else check(cudaMemsetAsync(states.data, 0, 2*n*sizeof(T), stream), "initialise incident planes");
        auto plane = [&](size_t t) { return states.data + (t % levels)*n; };
        auto differentiate_step = [&](size_t t) {
            const size_t row = (shot*nt+t)*nr;
            T* h = plane(reverse ? t+1 : t-1);
            dual<<<grid, block, 0, stream>>>(p_, now, old, plane(t-1), plane(t), plane(t+1), h);
            check(cudaGetLastError(), "advance tangent or scaled cotangent");
            std::swap(now, old);
            dual_loads<<<1, 1, 0, stream>>>(p_, h, sources, count, b.wavelet.data, t, now,
                b.receivers.data, reverse ? nr : 0, reverse ? input.data + row : nullptr,
                loss ? b.traces.data + row : nullptr, weights.size ? weights.data + row : nullptr);
            check(cudaGetLastError(), "inject transposed receiver loads and correct source derivative");
            interact<<<(n+255)/256, 256, 0, stream>>>(p_, h, now, input.data, gradient.data,
                                                      t == 1 ? total.data : nullptr);
            check(cudaGetLastError(), "apply incident field interaction");
            if (!reverse) {
                sample<<<(nr+127)/128, 128, 0, stream>>>(p_, now, b.receivers.data, nr,
                                                         b.traces.data + row);
                check(cudaGetLastError(), "sample tangent");
            }
        };
        for (size_t t = 1; t+1 < nt; ++t) {
            incident<<<grid, block, 0, stream>>>(p_, plane(t-1), plane(t), plane(t+1));
            check(cudaGetLastError(), "advance incident field");
            if (loss) {
                acquire<<<1, 128, 0, stream>>>(p_, plane(t+1), sources, count, b.wavelet.data, t,
                    b.receivers.data, nr, b.traces.data + (shot*nt+t)*nr);
            } else {
                inject<<<1, 1, 0, stream>>>(p_, plane(t+1), sources, count, b.wavelet.data, t);
            }
            check(cudaGetLastError(), "record incident field");
            if (!reverse) differentiate_step(t);
        }
        if (reverse)
            for (size_t t = nt-2; t; --t) differentiate_step(t);
    }
    if (reverse) (total.size ? total : gradient).download(result.gradient, stream);
    if (action != FieldAction::vjp) b.traces.download(result.traces, stream);
    b.error.download({&bad, 1}, stream);
    work.finish();
    if (bad) throw std::overflow_error("Nonfinite CUDA derivative field or trace");
}
