#include <wavesleuth/diffusion.hpp>

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using namespace wavesleuth;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class T>
void manufactured(Shape2D grid) {
    const auto n = grid.size();
    std::vector<T> coefficients(n), rhs(n), expected(n), residual(n);
    for (std::size_t i = 0; i < n; ++i) {
        coefficients[i] = i%11 == 0 ? 0 : (i%3 ? T{1} : T{.125});
        expected[i] = T(.4 + std::cos(double(i)*.74));
    }
    // Build the right hand side independently by adding equal and
    // opposite face contributions to a prescribed solution.
    const T tau = .5;
    rhs = expected;
    auto transfer = [&](std::size_t i, std::size_t j, T h) {
        const T a = coefficients[i], b = coefficients[j];
        if (a != 0 && b != 0) {
            const T t = tau*(2*a*b/(a+b))*(expected[i]-expected[j])/(h*h);
            rhs[i] += t;
            rhs[j] -= t;
        }
    };
    for (std::size_t i = 0; i < n; ++i) {
        if (i+grid.nz < n) transfer(i, i+grid.nz, .5);
        if ((i+1)%grid.nz) transfer(i, i+1, .75);
    }

    Diffusion<T> op(grid, .5, .75, coefficients);
    const CGOptions opt{100, sizeof(T) == 4 ? 1.e-5 : 1.e-11};
    const double target = norm<T>(rhs)*opt.rtol;
    const auto cpu = op.solve(rhs, tau, opt);
    check(cpu.status == "converged", "CPU control failed");
    for (bool fused : {false, true}) {
        const auto result = op.solve(rhs, tau, opt, Execution::cuda, fused);
        check(result.status == "converged" && result.true_residual <= target, "CUDA PCG failed");
        check(result.applications == result.residuals.size()+result.restarts, "Wrong apply count");
        op.apply(result.x, residual, 1, tau);
        for (std::size_t i = 0; i < n; ++i) residual[i] -= rhs[i];
        check(norm<T>(residual) <= 1.05*target, "Explicit CPU residual failed");
        for (std::size_t i = 0; i < n; ++i) residual[i] = result.x[i]-expected[i];
        check(norm<T>(residual) <= 1.05*target, "Manufactured field mismatch");
        for (std::size_t i = 0; i < n; ++i) residual[i] = result.x[i]-cpu.x[i];
        check(norm<T>(residual) <= 2.05*target, "CPU and CUDA differ beyond error bounds");
    }
    const auto initial = op.solve(rhs, tau, CGOptions{0}, Execution::cuda);
    check(initial.status == "iteration_limit" && !initial.applications, "Zero iteration limit");
    const auto identity = op.solve(rhs, 0, opt, Execution::cuda);
    check(identity.status == "converged" && identity.x == rhs, "Zero smoothing time");
}

void stopping() {
    Diffusion<double> op({1, 2}, 1., 1., std::vector<double>{1., 1.});
    const std::vector<double> b{1., 0.};
    const auto truncated = op.solve(b, 1., CGOptions{1}, Execution::cuda);
    check(truncated.status == "iteration_limit" && truncated.applications == 2 &&
          truncated.true_residual == .5, "Missing final residual check");
    const auto tolerance = op.solve(b, 1., CGOptions{2, 0., 1.}, Execution::cuda);
    check(tolerance.status == "converged" && tolerance.residuals.size() == 1, "Absolute tolerance");
    const auto zero = op.solve(std::vector<double>(2), 1., {}, Execution::cuda);
    check(zero.status == "converged" && !zero.applications, "Zero RHS");
    const auto tiny = op.solve(std::vector<double>{1e-220, 0}, 1., {}, Execution::cuda);
    check(tiny.status == "breakdown" && tiny.true_residual > 0, "Underflow hid nonzero residual");

    // The two finite values would overflow a naive difference. Both
    // disconnected faces and zero time give the identity map here.
    const std::vector<float> extremes{2.e38f, -2.e38f};
    for (float tau : {0.f, 1.f}) {
        Diffusion<float> pair({2, 1}, 1., 1., std::vector<float>{1.f, 1.f-tau});
        const auto same = pair.solve(extremes, tau, {}, Execution::cuda);
        check(same.status == "converged" && same.x == extremes, "Inactive face produced overflow");
    }
}
}  // namespace

int main() {
    if (!wavesleuth::cuda_available()) return 77;
    try {
        stopping();
        for (auto shape : {Shape2D{1, 1}, Shape2D{1, 37}, Shape2D{29, 1}, Shape2D{65, 67}}) {
            manufactured<float>(shape);
            manufactured<double>(shape);
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
