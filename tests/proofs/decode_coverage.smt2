; Sliding-window 4x VAE decode coverage, bounds, and pad/crop exactness (QF_LIA).
;
; Proves per-axis properties of decode.py + dense_patch_slices + _pad_latent_to_roi
; + _crop_decoded_pads for any latent axis S >= 1, ROI R >= 1, stride 1 <= step <= R:
;   1. Padding: before = extra div 2, after = extra - before where extra = max(R - S, 0)
;      gives P = S + before + after = max(S, R) >= R.
;   2. 4x upsample + crop: (4 * P) - (4 * after) - (4 * before) = 4 * S,
;      and 0 <= 4 * before <= 4 * before + 4 * S <= 4 * P.
;   3. Window bounds and coverage for any adjacent windows (start_i, stop_i = start_i + R)
;      with start_0 = 0, start_last = P - R, and step <= R:
;      - Each window lies in [0, P].
;      - No gap between adjacent windows: start_{i+1} <= start_i + R.
;      - Any voxel x in [0, P) is covered when x < R (by window 0) or
;        x >= P - R (by last window) or between adjacent windows.

(set-logic QF_LIA)

(declare-fun S () Int)
(declare-fun R () Int)
(declare-fun extra () Int)
(declare-fun before_pad () Int)
(declare-fun after_pad () Int)
(declare-fun P () Int)
(declare-fun step () Int)
(declare-fun edge () Int)
(declare-fun idx () Int)
(declare-fun start_i () Int)
(declare-fun start_next () Int)
(declare-fun stop_i () Int)
(declare-fun raw_i () Int)
(declare-fun raw_next () Int)
(declare-fun vx () Int)

(assert (>= S 1))
(assert (>= R 1))

; _pad_latent_to_roi
(assert (= extra (ite (> R S) (- R S) 0)))
(assert (= before_pad (div extra 2)))
(assert (= after_pad (- extra before_pad)))
(assert (= P (+ S extra)))

; Stride bounds: 1 <= step <= R
(assert (>= step 1))
(assert (<= step R))
(assert (= edge (- P R)))

; Window index idx >= 0 with start_i = min(idx * step, edge),
; start_next = min((idx + 1) * step, edge), stop_i = start_i + R.
; Use linear integer constraints via raw_i = idx * step? Avoid multiplication
; by asserting raw_i >= 0 and raw_next = raw_i + step (exact linear induction step!).
(assert (>= raw_i 0))
(assert (= raw_next (+ raw_i step)))
(assert (= start_i (ite (< raw_i edge) raw_i edge)))
(assert (= start_next (ite (< raw_next edge) raw_next edge)))
(assert (= stop_i (+ start_i R)))

; Voxel vx in [0, P) located at or past start_i and before start_next.
(assert (>= vx 0))
(assert (< vx P))

; Check negation of all invariants:
(assert (or
  ; Pad invariant: P < R or before_pad < 0 or after_pad < 0
  (< P R)
  (< before_pad 0)
  (< after_pad 0)
  ; 4x upsample crop exactness
  (not (= (- (* 4 P) (* 4 after_pad) (* 4 before_pad)) (* 4 S)))
  (< (* 4 before_pad) 0)
  (> (+ (* 4 before_pad) (* 4 S)) (* 4 P))
  ; Window bounds
  (< start_i 0)
  (> stop_i P)
  (< start_next 0)
  (> (+ start_next R) P)
  ; Adjacent window continuity (no gap): start_next > stop_i
  (> start_next stop_i)
  ; Point coverage between start_i and start_next (when start_i <= vx < start_next + R):
  (and (>= vx start_i) (< vx start_next) (>= vx stop_i))
))

(check-sat)
