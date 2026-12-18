#pragma once

#include "g2m/dsv41_engine.hpp"
#include "g2m/model_backend.hpp"

namespace g2m {

// Concrete zero-overhead ModelBackend adapter over Dsv41Engine.
// Keeps Dsv41Engine's hot QMAN execution path completely devirtualized while exposing the
// standard ModelBackend contract to serving/control-plane layers.
class Dsv41ModelBackend final : public ModelBackend {
public:
    explicit Dsv41ModelBackend(Dsv41Engine& engine, int rank = 0, int world_size = 1, int max_slots_per_rank = 1,
                               int vocab_size = 129280);

    const ModelCapabilities& capabilities() const noexcept override { return caps_; }
    HbmBudgetSnapshot hbm_budget_snapshot() const override;
    DecodeStepResult decode_step(const DecodeStepRequest& req) override;
    void release_slot(int slot) override;
    void shutdown() override;

    Dsv41Engine& engine() noexcept { return engine_; }
    const Dsv41Engine& engine() const noexcept { return engine_; }

private:
    Dsv41Engine& engine_;
    int rank_ = 0;
    ModelCapabilities caps_{};
};

}  // namespace g2m
