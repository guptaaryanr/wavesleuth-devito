#include "wavesleuth/material.hpp"

#include <array>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

using wavesleuth::Shape2D;
using wavesleuth::squared_slowness;

// Keep checks active when NDEBUG is defined.
void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Error, typename Operation>
void expect_error(Operation operation, const char* message) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(message);
}

void test_material_values() {
    const Shape2D shape{2, 3};
    const std::array velocity{1.0F, 1.5F, 2.0F, 2.5F, 3.0F, 4.0F};
    const std::array expected{1.0F, 4.0F / 9, 0.25F, 4.0F / 25, 1.0F / 9, 0.0625F};
    std::array<float, 6> output{};
    require(shape.size() == 6, "Wrong grid element count");
    squared_slowness(shape, velocity, output);
    require(output == expected, "Wrong squared slowness on the 2 x 3 grid");

    // A float64 intermediate or squaring 1/v instead differs by one float32 ULP.
    const std::array speed{3.2F};
    std::array<float, 1> m{};
    squared_slowness({1, 1}, speed, m);
    require(m[0] == 0.09765624F, "Velocity squared must round in float32 before the reciprocal");
}

void test_shape_errors() {
    const std::array velocity{1.0F, 2.0F};
    std::array output{-1.0F, -2.0F};
    const auto original = output;
    for (const Shape2D shape : {Shape2D{0, 1}, Shape2D{1, 0}, Shape2D{2, 2}, Shape2D{1, 1}}) {
        expect_error<std::invalid_argument>([&] { squared_slowness(shape, velocity, output); },
                                            "Accepted an empty or mismatched grid");
    }
    const Shape2D too_large{std::numeric_limits<std::size_t>::max() / 2 + 1, 2};
    expect_error<std::overflow_error>([&] { squared_slowness(too_large, velocity, output); },
                                      "Accepted an overflowing shape");
    expect_error<std::invalid_argument>(
        [&] { squared_slowness({1, 2}, std::span(velocity).first(1), output); },
        "Accepted truncated velocity");
    expect_error<std::invalid_argument>(
        [&] { squared_slowness({1, 2}, velocity, std::span(output).first(1)); },
        "Accepted truncated output");
    require(output == original, "Shape error modified output");
}

void test_velocity_errors() {
    using Limits = std::numeric_limits<float>;
    for (const float v : {0.0F, -1.0F, Limits::quiet_NaN(), Limits::infinity(),
                          Limits::max(), Limits::min(), 1.0e-20F}) {
        const std::array velocity{1.0F, v};
        std::array output{-1.0F, -2.0F};
        const auto original = output;
        expect_error<std::invalid_argument>([&] { squared_slowness({2, 1}, velocity, output); },
                                            "Accepted an invalid velocity or float32 overflow");
        require(output == original, "Invalid last value left a partial result");
    }
}

void test_buffer_overlap() {
    std::array values{1.0F, 2.0F, 3.0F, 4.0F};
    const auto original = values;
    const auto first = std::span(values).first(2);
    const auto middle = std::span(values).subspan(1, 2);
    expect_error<std::invalid_argument>([&] { squared_slowness({1, 2}, first, first); },
                                        "Accepted in-place conversion");
    expect_error<std::invalid_argument>([&] { squared_slowness({1, 2}, first, middle); },
                                        "Accepted overlap with the end of the input");
    expect_error<std::invalid_argument>([&] { squared_slowness({1, 2}, middle, first); },
                                        "Accepted overlap with the start of the input");
    require(values == original, "Overlap error modified storage");

    squared_slowness({1, 2}, first, std::span(values).last(2));
    require(values == std::array{1.0F, 2.0F, 1.0F, 0.25F}, "Adjacent buffers failed");
}

}  // namespace

int main() {
    try {
        test_material_values();
        test_shape_errors();
        test_velocity_errors();
        test_buffer_overlap();
    } catch (const std::exception& e) {
        std::cerr << "Material test failed: " << e.what() << '\n';
        return 1;
    }
    std::cout << "Material tests passed\n";
}
