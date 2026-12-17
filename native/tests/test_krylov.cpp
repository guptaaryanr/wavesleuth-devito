#include <wavesleuth/krylov.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace wavesleuth;

void check(bool pass, const char* message) {
    if (!pass) throw std::runtime_error(message);
}

template<class F>
void rejects(F call) {
    try { call(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Invalid solver input accepted");
}

template<class T>
void check_solver() {
    const LinearMap<T> a = [](auto x, auto y) {
        y[0] = 4*x[0]+x[1];
        y[1] = x[0]+3*x[1];
    };
    const LinearMap<T> jacobi = [](auto r, auto z) { z[0] = r[0]/4; z[1] = r[1]/3; };
    const std::vector<T> rhs{1, 2}, zero(2);
    const double tol = sizeof(T) == 4 ? 1.e-6 : 1.e-13;
    for (bool pcg : {false, true}) {
        const auto cg = conjugate_gradient<T>(a, rhs, {2, tol}, pcg ? jacobi : LinearMap<T>{});
        check(cg.status == "converged" && cg.residuals.size() == 3 && cg.applications == 3,
              "Unexpected CG accounting");
        check(std::abs(cg.x[0]-1./11) < tol && std::abs(cg.x[1]-7./11) < tol && cg.true_residual < 3*tol,
              "Incorrect solution");
    }
    auto initial = conjugate_gradient<T>(a, zero, {});
    check(initial.status == "converged" && initial.applications == 0 && initial.x == zero, "Zero load failed");
    check(conjugate_gradient<T>(a, rhs, {0}).status == "iteration_limit", "Ignored zero budget");
    check(conjugate_gradient<T>(a, rhs, {1, 0, 3}).applications == 0, "Ignored absolute tolerance");
    check(conjugate_gradient<T>(a, rhs, {1, 1}).applications == 0, "Ignored relative tolerance");
    auto limited = conjugate_gradient<T>(a, rhs, {1});
    check(limited.status == "iteration_limit" && limited.residuals.size() == 2 &&
          limited.applications == 2 && limited.true_residual > tol, "Ignored iteration limit");

    const LinearMap<T> negative = [](auto x, auto y) { y[0] = -x[0]; y[1] = -x[1]; };
    const LinearMap<T> invalid = [](auto, auto y) { y[0] = y[1] = std::numeric_limits<T>::infinity(); };
    for (auto map : {negative, invalid}) {
        const auto breakdown = conjugate_gradient<T>(map, rhs, {});
        check(breakdown.status == "breakdown" && breakdown.x == zero, "Invalid curvature accepted");
        check(conjugate_gradient<T>(a, rhs, {}, map).status == "breakdown", "Invalid inverse accepted");
    }
    rejects([&] { conjugate_gradient<T>(a, rhs, {1, -1}); });
    rejects([&] { conjugate_gradient<T>(a, rhs, {1, 0, 0, 0}); });
    rejects([&] { conjugate_gradient<T>({}, rhs, {}); });
    rejects([&] { conjugate_gradient<T>(a, {}, {}); });
    rejects([&] { dot<T>(rhs, {}); });

    std::vector<T> b(32771);
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = T(int(i%29)-14);
    const auto identity = [](std::span<const T> x, std::span<T> y) { std::copy(x.begin(), x.end(), y.begin()); };
    const auto large = conjugate_gradient<T>(identity, b, {2, tol, 0, 3});
    check(dot<T>(b, b, 3) == dot<T>(b, b, 1) && large.status == "converged" &&
          large.residuals.size() == 2 && large.x == b, "Parallel reduction or updates failed");
}
}  // namespace

int main() {
    try {
        check_solver<float>();
        check_solver<double>();
        for (double scale : {1.e-200, 1.e200}) {
            const std::vector<double> x{3*scale, 4*scale};
            check(std::abs(norm<double>(x)/scale - 5.) < 1.e-14, "Unstable residual norm");
        }
        std::cout << "Krylov checks passed\n";
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
