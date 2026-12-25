#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace hnswlib {

// Research decision policy, not a codec parameter or persistent ABI.
struct HareUtilityPolicy {
    double recall_bonus = 0.05;
    double recall_saturation = 0.005;
    double preferred_mean_ms = 0; // zero disables resource term
    double preferred_payload_mib = 0;
    double preferred_p95_ms = 0;
    double latency_overage_weight = 0.25;
    double latency_overage_exponent = 2;
    double payload_overage_weight = 0.25;
    double payload_overage_exponent = 2;
    double p95_overage_weight = 0.25;
    double p95_overage_exponent = 2;

    void validate() const {
        for (double v : {recall_bonus, preferred_mean_ms, preferred_payload_mib,
                         preferred_p95_ms, latency_overage_weight,
                         payload_overage_weight, p95_overage_weight})
            if (!std::isfinite(v) || v < 0)
                throw std::invalid_argument("invalid nonnegative HARE utility parameter");
        if (!std::isfinite(recall_saturation) || recall_saturation <= 0)
            throw std::invalid_argument("recall saturation must be positive");
        for (double v : {latency_overage_exponent, payload_overage_exponent,
                         p95_overage_exponent})
            if (!std::isfinite(v) || v < 1)
                throw std::invalid_argument("overage exponent must be >= 1");
        if (!preferred_mean_ms && !preferred_payload_mib && !preferred_p95_ms)
            throw std::invalid_argument("utility objective requires at least one preferred resource budget");
    }
};

struct HareUtilityScore {
    double recall_reward, mean_penalty, payload_penalty, p95_penalty;
    double total() const { return recall_reward-mean_penalty-payload_penalty-p95_penalty; }
};

inline double hare_overage(double measured, double preferred, double weight, double exponent) {
    if (!preferred || !weight || measured <= preferred) return 0;
    return weight*std::pow((measured-preferred)/preferred, exponent);
}

// The caller filters hard constraints separately. Scores are independent of
// the candidate population; budget satisfaction is flat below the preference.
inline HareUtilityScore hare_utility(const HareUtilityPolicy& p, double target,
                                     double recall, double mean_ms,
                                     double payload_mib, double p95_ms) {
    HareUtilityScore s{
        -p.recall_bonus*std::expm1(-std::max(0.0,recall-target)/p.recall_saturation),
        hare_overage(mean_ms,p.preferred_mean_ms,p.latency_overage_weight,p.latency_overage_exponent),
        hare_overage(payload_mib,p.preferred_payload_mib,p.payload_overage_weight,p.payload_overage_exponent),
        hare_overage(p95_ms,p.preferred_p95_ms,p.p95_overage_weight,p.p95_overage_exponent)};
    if (!std::isfinite(s.total()))
        throw std::overflow_error("nonfinite HARE utility score");
    return s;
}

} // namespace hnswlib
