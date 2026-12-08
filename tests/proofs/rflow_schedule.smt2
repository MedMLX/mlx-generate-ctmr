; RFlow monotone schedule and fractional next_timestep truncation invariants (QF_LRA).
;
; Proves for any monotonically non-increasing non-negative schedule
; t0 >= t1 >= t2 >= t3 >= 0 (with final next_t = 0) and integer truncations
; trunc_i = floor(next_i) satisfying 0 <= next_i - trunc_i < 1:
;   1. Every step difference diff_i = t_i - trunc_i >= 0 (hence dt_i = diff_i / T >= 0).
;   2. Telescoping sum of step differences satisfies t0 <= sum_i diff_i < t0 + 3,
;      so for N steps with T = 1000, t0 / T <= sum(dt) < (t0 + N - 1) / T.

(set-logic QF_LRA)

(declare-fun t0 () Real)
(declare-fun t1 () Real)
(declare-fun t2 () Real)
(declare-fun t3 () Real)

(declare-fun trunc0 () Real)
(declare-fun trunc1 () Real)
(declare-fun trunc2 () Real)

(declare-fun d0 () Real)
(declare-fun d1 () Real)
(declare-fun d2 () Real)
(declare-fun d3 () Real)

; Monotone non-increasing non-negative schedule.
(assert (>= t0 t1))
(assert (>= t1 t2))
(assert (>= t2 t3))
(assert (>= t3 0.0))

; Integer truncation semantics for non-negative next_timestep:
; trunc_i <= next_i < trunc_i + 1 and trunc_i >= 0.
(assert (>= trunc0 0.0))
(assert (<= trunc0 t1))
(assert (< (- t1 trunc0) 1.0))

(assert (>= trunc1 0.0))
(assert (<= trunc1 t2))
(assert (< (- t2 trunc1) 1.0))

(assert (>= trunc2 0.0))
(assert (<= trunc2 t3))
(assert (< (- t3 trunc2) 1.0))

; Step differences matching step_rflow's (t - int(next_t)).
(assert (= d0 (- t0 trunc0)))
(assert (= d1 (- t1 trunc1)))
(assert (= d2 (- t2 trunc2)))
(assert (= d3 (- t3 0.0)))

; Negation of conjunction of invariants:
;   (a) All d_i >= 0
;   (b) t0 <= d0 + d1 + d2 + d3 < t0 + 3.0
(assert (or
  (< d0 0.0)
  (< d1 0.0)
  (< d2 0.0)
  (< d3 0.0)
  (< (+ d0 d1 d2 d3) t0)
  (>= (+ d0 d1 d2 d3) (+ t0 3.0))
))

(check-sat)
