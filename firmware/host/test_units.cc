// Unit checks of the detector's arithmetic against values the Python package computed.
// Exact equality is the point: each function copies numpy's formula, operation by operation.
#include <cstdio>

#include "detector.h"

namespace {

int g_failures = 0;

#define CHECK(condition)                                               \
  do {                                                                 \
    if (!(condition)) {                                                \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition); \
      ++g_failures;                                                    \
    }                                                                  \
  } while (0)

// contracts.quantize and contracts.dequantize with scale 0.04702558368444443, zero point -11.
void QuantizeMatchesPython() {
  const edgeml::QuantParams q = {0.04702558368444443f, -11};
  const float in[] = {0.0f,
                      0.023512791842222214f,
                      -0.023512791842222214f,
                      0.07053837180137634f,
                      -0.11756396293640137f,
                      7.0f,
                      -7.0f,
                      0.12345670163631439f};
  const int expected[] = {-11, -10, -12, -10, -14, 127, -128, -8};
  for (int i = 0; i < 8; ++i) {
    CHECK(edgeml::Quantize(in[i], q) == expected[i]);
  }
  CHECK(edgeml::Dequantize(-128, q) == -5.501993179321289f);
  CHECK(edgeml::Dequantize(-11, q) == 0.0f);
  CHECK(edgeml::Dequantize(0, q) == 0.5172814130783081f);
  CHECK(edgeml::Dequantize(127, q) == 6.489530563354492f);
}

// numpy.quantile with the default linear method, both branches of its interpolation.
void QuantileMatchesNumpy() {
  double a[] = {3.0, 1.0, 2.0, 10.0};
  CHECK(edgeml::Quantile(a, 4, 0.999) == 9.979);
  double b[] = {1.0, 2.0, 3.0, 4.0, 5.0};
  CHECK(edgeml::Quantile(b, 5, 0.1) == 1.4);
  double c[] = {4.25};
  CHECK(edgeml::Quantile(c, 1, 0.999) == 4.25);
  double d[] = {0.5, 0.25, 0.125, 1.75, 1e3, 2.0, 3.5};
  CHECK(edgeml::Quantile(d, 7, 0.999) == 994.0209999999997);
}

void WindowRuleNeedsWindowMinusOneAlarmsInARow() {
  edgeml::WindowRule rule;
  for (int i = 0; i < edgeml::kWindow - 2; ++i) {
    CHECK(!rule.Push(true));
  }
  CHECK(rule.Push(true));    // the (kWindow - 1)th alarm in a row
  CHECK(rule.Push(true));    // and every one after it
  CHECK(!rule.Push(false));  // a quiet window starts over
  CHECK(!rule.Push(true));
}

void ConstantChannelKeepsScaleOne() {
  float rows[4 * edgeml::kChannels];
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < edgeml::kChannels; ++c) {
      rows[r * edgeml::kChannels + c] = c == 0 ? 7.5f : static_cast<float>(r + c);
    }
  }
  edgeml::Standardizer standardizer;
  standardizer.Fit(rows, 4);
  float out[edgeml::kChannels];
  standardizer.Apply(rows, out);
  CHECK(out[0] == 0.0f);  // (7.5 - 7.5) / 1, not a division by ~0
  // Channel 1 holds 1, 2, 3, 4: mean 2.5, population std sqrt(1.25).
  CHECK(out[1] == -1.5f / static_cast<float>(1.118033988749895));
}

}  // namespace

int main() {
  QuantizeMatchesPython();
  QuantileMatchesNumpy();
  WindowRuleNeedsWindowMinusOneAlarmsInARow();
  ConstantChannelKeepsScaleOne();
  std::printf("unit checks: %s\n", g_failures == 0 ? "PASS" : "FAIL");
  return g_failures == 0 ? 0 : 1;
}
