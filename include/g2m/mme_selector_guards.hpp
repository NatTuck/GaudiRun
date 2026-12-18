#pragma once

#include <stdexcept>
#include <string>

namespace g2m {

// Phase 4A W0.1 (ICD-2 §4 / SE-5): Fail-closed MME template selectors & D4 compatibility guard.
// Zero hardware/Synapse dependencies so L0 unit tests (`test_safety_guards`) verify every throw path directly.

inline void validate_dfly2_offload_compat(bool dfly2_enabled, bool host_kv_offload) {
    if (dfly2_enabled && host_kv_offload) {
        throw std::runtime_error(
            "dsv41: fail-closed (D4): DFly2 drafter cannot be enabled with host_kv_offload "
            "(DFly2 is frozen with DP4; disable host_kv_offload or use --drafter dspark)");
    }
}

template <typename Tmpl>
inline const Tmpl& pick_c1_tree_mme_checked(int T,
                                            const Tmpl& t6,
                                            const Tmpl& t8,
                                            const Tmpl& t12) {
    switch (T) {
        case 6:  return t6;
        case 8:  return t8;
        case 12: return t12;
        default:
            throw std::invalid_argument(
                "dsv41: fail-closed pick_c1_tree_mme: unsupported C1 tree token count T=" + std::to_string(T) +
                " (supported: {6,8,12})");
    }
}

template <typename Tmpl>
inline const Tmpl& pick_verify_mme_checked(int T,
                                           const Tmpl& t6,
                                           const Tmpl& t12,
                                           const Tmpl& t24,
                                           const Tmpl& t48,
                                           const Tmpl& t96) {
    switch (T) {
        case 6:  return t6;
        case 12: return t12;
        case 24: return t24;
        case 48: return t48;
        case 96: return t96;
        default:
            throw std::invalid_argument(
                "dsv41: fail-closed pick_ver_mme: unsupported verify token count T=" + std::to_string(T) +
                " (supported: {6,12,24,48,96})");
    }
}

template <typename Tmpl>
inline const Tmpl& pick_verify_mme_checked(int T,
                                           const Tmpl& t6,
                                           const Tmpl& t12,
                                           const Tmpl& t24,
                                           const Tmpl& t48,
                                           const Tmpl& t96,
                                           const Tmpl& t128) {
    switch (T) {
        case 6:   return t6;
        case 12:  return t12;
        case 24:  return t24;
        case 48:  return t48;
        case 96:  return t96;
        case 128: return t128;
        default:
            throw std::invalid_argument(
                "dsv41: fail-closed pick_ver_mme: unsupported verify token count T=" + std::to_string(T) +
                " (supported: {6,12,24,48,96,128})");
    }
}

template <typename Tmpl>
inline const Tmpl& pick_draft_mme_checked(int B_local,
                                          const Tmpl& t5,
                                          const Tmpl& t12,
                                          const Tmpl& t24,
                                          const Tmpl& t40,
                                          const Tmpl& t80) {
    switch (B_local) {
        case 1:  return t5;
        case 2:  return t12;
        case 4:  return t24;
        case 8:  return t40;
        case 16: return t80;
        default:
            throw std::invalid_argument(
                "dsv41: fail-closed pick_drf_mme: unsupported draft B_local=" + std::to_string(B_local) +
                " (supported: {1,2,4,8,16})");
    }
}

inline int pick_draft_m_mme_checked(int B_local) {
    switch (B_local) {
        case 1:  return 5;
        case 2:  return 12;
        case 4:  return 24;
        case 8:  return 40;
        case 16: return 80;
        default:
            throw std::invalid_argument(
                "dsv41: fail-closed pick_draft_m_mme: unsupported draft B_local=" + std::to_string(B_local) +
                " (supported: {1,2,4,8,16})");
    }
}

template <typename Tmpl>
inline const Tmpl& pick_dfly_mme_checked(int T,
                                         const Tmpl& t6,
                                         const Tmpl& t12,
                                         const Tmpl& t24,
                                         const Tmpl& t48,
                                         const Tmpl& t96) {
    switch (T) {
        case 6:  return t6;
        case 12: return t12;
        case 24: return t24;
        case 48: return t48;
        case 96: return t96;
        default:
            throw std::invalid_argument(
                "dsv41: fail-closed pick_mme (dfly2): unsupported T=" + std::to_string(T) +
                " (supported: {6,12,24,48,96})");
    }
}

template <typename Tmpl>
inline const Tmpl& pick_verify_b_mme_checked(int B_local,
                                             const Tmpl& b1,
                                             const Tmpl& b2,
                                             const Tmpl& b4,
                                             const Tmpl& b8,
                                             const Tmpl& b16) {
    switch (B_local) {
        case 1:  return b1;
        case 2:  return b2;
        case 4:  return b4;
        case 8:  return b8;
        case 16: return b16;
        default:
            throw std::invalid_argument(
                "dsv41: fail-closed pick_ver_b_mme: unsupported verify B_local=" + std::to_string(B_local) +
                " (supported: {1,2,4,8,16})");
    }
}

template <typename Tmpl>
inline const Tmpl& pick_draft_tloc_mme_checked(int T_loc,
                                               const Tmpl& t5,
                                               const Tmpl& t10,
                                               const Tmpl& t20,
                                               const Tmpl& t40,
                                               const Tmpl& t80) {
    switch (T_loc) {
        case 5:  return t5;
        case 10: return t10;
        case 20: return t20;
        case 40: return t40;
        case 80: return t80;
        default:
            throw std::invalid_argument(
                "dsv41: fail-closed pick_drf_tloc_mme: unsupported draft T_loc=" + std::to_string(T_loc) +
                " (supported: {5,10,20,40,80})");
    }
}

template <typename Tmpl>
inline const Tmpl& pick_dfly_b_mme_checked(int B_local,
                                           const Tmpl& t1,
                                           const Tmpl& t2,
                                           const Tmpl& t4,
                                           const Tmpl& t8,
                                           const Tmpl& t16) {
    switch (B_local) {
        case 1:  return t1;
        case 2:  return t2;
        case 4:  return t4;
        case 8:  return t8;
        case 16: return t16;
        default:
            throw std::invalid_argument(
                "dsv41: fail-closed pick_b (dfly2): unsupported B_local=" + std::to_string(B_local) +
                " (supported: {1,2,4,8,16})");
    }
}

}  // namespace g2m
