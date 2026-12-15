//! Analytical spring-damper physics solver with interruptible re-targeting.
//!
//! Solves `m * x'' + c * x' + k * (x - target) = 0` in closed form across
//! under-damped, critically damped, and over-damped regimes, preserving exact
//! velocity when re-targeted mid-transition.

use bytemuck::{Pod, Zeroable};

/// Configuration parameters for a damped harmonic oscillator.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct SpringParams {
    /// Spring stiffness constant `k` (`N/m`).
    pub stiffness: f32,
    /// Damping coefficient `c` (`N*s/m`).
    pub damping: f32,
    /// Oscillator mass `m` (`kg`), clamped above `1e-6`.
    pub mass: f32,
}

impl Default for SpringParams {
    #[inline]
    fn default() -> Self {
        Self {
            stiffness: 280.0,
            damping: 24.0,
            mass: 1.0,
        }
    }
}

impl SpringParams {
    #[inline]
    pub const fn new(stiffness: f32, damping: f32, mass: f32) -> Self {
        Self {
            stiffness,
            damping,
            mass,
        }
    }

    /// Computes a critically damped parameter set for a given stiffness and mass.
    #[inline]
    pub fn critically_damped(stiffness: f32, mass: f32) -> Self {
        let m = mass.max(1e-6);
        let k = stiffness.max(0.0);
        let c = 2.0 * (k * m).sqrt();
        Self {
            stiffness: k,
            damping: c,
            mass: m,
        }
    }

    /// Returns the dimensionless damping ratio `zeta = c / (2 * sqrt(k * m))`.
    #[inline]
    pub fn damping_ratio(self) -> f32 {
        let m = self.mass.max(1e-6);
        let k = self.stiffness.max(1e-6);
        self.damping.max(0.0) / (2.0 * (k * m).sqrt())
    }

    /// Constructs spring parameters calibrated to settle (~98%+ convergence) in `duration_ms`.
    #[inline]
    pub fn from_duration_ms(duration_ms: f32, damping_ratio: f32, mass: f32) -> Self {
        let m = mass.max(1e-6);
        let dur_s = (duration_ms / 1000.0).max(0.01);
        let zeta = damping_ratio.clamp(0.35, 1.5);
        let wn = 6.0 / (zeta * dur_s);
        let k = m * wn * wn;
        let c = 2.0 * zeta * (k * m).sqrt();
        Self {
            stiffness: k,
            damping: c,
            mass: m,
        }
    }

    /// Analytically estimates the settling time in seconds for these spring parameters.
    #[inline]
    pub fn estimated_settling_sec(self) -> f32 {
        let m = self.mass.max(1e-6);
        let k = self.stiffness.max(1e-6);
        let wn = (k / m).sqrt();
        let zeta = self.damping.max(0.0) / (2.0 * (k * m).sqrt());
        let est = if zeta <= 1.0001 {
            6.0 / (zeta.max(0.05) * wn)
        } else {
            let r_slow = wn * (zeta - (zeta * zeta - 1.0).sqrt());
            6.0 / r_slow.max(1e-3)
        };
        est.clamp(0.02, 30.0)
    }
}

/// Damping regime classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpringRegime {
    UnderDamped,
    CriticallyDamped,
    OverDamped,
}

/// Stateful 1D analytical spring solver supporting zero-snap re-targeting.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct SpringState {
    pub params: SpringParams,
    pub value: f32,
    pub target: f32,
    pub velocity: f32,
    /// `1` when at rest (`value == target && velocity == 0.0`), `0` while active.
    pub settled: u32,
}

impl Default for SpringState {
    #[inline]
    fn default() -> Self {
        Self::settled_at(0.0)
    }
}

impl SpringState {
    const SETTLE_POS_EPS: f64 = 1e-4;
    const SETTLE_VEL_EPS: f64 = 1e-4;
    const CRIT_EPS: f64 = 1e-5;

    /// Creates a spring resting at `value` with no active motion.
    #[inline]
    pub const fn settled_at(value: f32) -> Self {
        Self {
            params: SpringParams {
                stiffness: 280.0,
                damping: 24.0,
                mass: 1.0,
            },
            value,
            target: value,
            velocity: 0.0,
            settled: 1,
        }
    }

    /// Creates a new spring starting at `initial_value` with `initial_velocity`
    /// toward `target`.
    #[inline]
    pub fn new(
        initial_value: f32,
        target: f32,
        initial_velocity: f32,
        params: SpringParams,
    ) -> Self {
        let mut s = Self {
            params,
            value: initial_value,
            target,
            velocity: initial_velocity,
            settled: 0,
        };
        s.check_settled();
        s
    }

    /// Returns `true` when the spring has converged to `target` with negligible velocity.
    #[inline]
    pub const fn is_settled(&self) -> bool {
        self.settled != 0
    }

    /// Classifies the damping regime of this spring's parameters.
    #[inline]
    pub fn regime(&self) -> SpringRegime {
        let m = (self.params.mass as f64).max(1e-6);
        let k = (self.params.stiffness as f64).max(1e-9);
        let c = (self.params.damping as f64).max(0.0);
        let zeta = c / (2.0 * (k * m).sqrt());
        if zeta < 1.0 - Self::CRIT_EPS {
            SpringRegime::UnderDamped
        } else if zeta <= 1.0 + Self::CRIT_EPS {
            SpringRegime::CriticallyDamped
        } else {
            SpringRegime::OverDamped
        }
    }

    /// Computes total mechanical energy `0.5 * k * (x - target)^2 + 0.5 * m * v^2`.
    #[inline]
    pub fn mechanical_energy(&self) -> f64 {
        let dx = (self.value as f64) - (self.target as f64);
        let v = self.velocity as f64;
        let k = (self.params.stiffness as f64).max(0.0);
        let m = (self.params.mass as f64).max(1e-6);
        0.5 * k * dx * dx + 0.5 * m * v * v
    }

    /// Snaps the spring immediately to `value` with zero velocity.
    #[inline]
    pub fn snap_to(&mut self, value: f32) {
        self.value = value;
        self.target = value;
        self.velocity = 0.0;
        self.settled = 1;
    }

    /// Interrupts any active motion and re-targets to `new_target` while preserving
    /// the current position and velocity seamlessly.
    #[inline]
    pub fn retarget(&mut self, new_target: f32) {
        self.target = new_target;
        self.settled = 0;
        self.check_settled();
    }

    /// Re-targets with updated spring parameters while preserving current position and velocity.
    #[inline]
    pub fn retarget_with_params(&mut self, new_target: f32, new_params: SpringParams) {
        self.params = new_params;
        self.target = new_target;
        self.settled = 0;
        self.check_settled();
    }

    #[inline]
    fn check_settled(&mut self) {
        let dx = ((self.value as f64) - (self.target as f64)).abs();
        let dv = (self.velocity as f64).abs();
        if dx <= Self::SETTLE_POS_EPS && dv <= Self::SETTLE_VEL_EPS {
            self.value = self.target;
            self.velocity = 0.0;
            self.settled = 1;
        }
    }

    /// Advances the spring analytically by `dt_sec` seconds.
    ///
    /// Returns the updated `value`.
    #[inline]
    pub fn step(&mut self, dt_sec: f32) -> f32 {
        if self.settled != 0 || dt_sec <= 0.0 {
            return self.value;
        }

        let dt = dt_sec as f64;
        let m = (self.params.mass as f64).max(1e-6);
        let k = self.params.stiffness as f64;
        let c = (self.params.damping as f64).max(0.0);

        if k <= 0.0 {
            // Degenerate zero-stiffness spring: snap cleanly to target.
            self.snap_to(self.target);
            return self.value;
        }

        let target = self.target as f64;
        let y0 = (self.value as f64) - target;
        let v0 = self.velocity as f64;

        let omega0 = (k / m).sqrt();
        let zeta = c / (2.0 * (k * m).sqrt());

        let (y, v) = if zeta < 1.0 - Self::CRIT_EPS {
            // Under-damped: oscillatory decay.
            let omega_d = omega0 * (1.0 - zeta * zeta).sqrt();
            let decay = (-zeta * omega0 * dt).exp();
            let a = y0;
            let b = (v0 + zeta * omega0 * y0) / omega_d;
            let (sin_t, cos_t) = (omega_d * dt).sin_cos();

            let y = decay * (a * cos_t + b * sin_t);
            let v = decay
                * ((b * omega_d - zeta * omega0 * a) * cos_t
                    - (a * omega_d + zeta * omega0 * b) * sin_t);
            (y, v)
        } else if zeta <= 1.0 + Self::CRIT_EPS {
            // Critically damped: fastest non-oscillatory approach.
            let decay = (-omega0 * dt).exp();
            let a = y0;
            let b = v0 + omega0 * y0;
            let linear = a + b * dt;
            let y = decay * linear;
            let v = decay * (b - omega0 * linear);
            (y, v)
        } else {
            // Over-damped: sum of two real decaying exponentials.
            let gamma = omega0 * (zeta * zeta - 1.0).sqrt();
            let r1 = -omega0 * zeta + gamma;
            let r2 = -omega0 * zeta - gamma;
            let inv_2g = 0.5 / gamma;
            let c1 = (v0 - r2 * y0) * inv_2g;
            let c2 = (r1 * y0 - v0) * inv_2g;
            let e1 = (r1 * dt).exp();
            let e2 = (r2 * dt).exp();

            let y = c1 * e1 + c2 * e2;
            let v = c1 * r1 * e1 + c2 * r2 * e2;
            (y, v)
        };

        self.value = (target + y) as f32;
        self.velocity = v as f32;
        self.check_settled();
        self.value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_damping_conserves_energy() {
        let params = SpringParams::new(100.0, 0.0, 1.0);
        let mut spring = SpringState::new(0.0, 1.0, 2.5, params);
        assert_eq!(spring.regime(), SpringRegime::UnderDamped);

        let e0 = spring.mechanical_energy();
        for _ in 0..240 {
            spring.step(1.0 / 120.0);
            let e = spring.mechanical_energy();
            assert!(
                (e - e0).abs() < 1e-4,
                "energy drifted: initial={e0}, current={e}"
            );
        }
    }

    #[test]
    fn analytical_step_invariance_across_regimes() {
        let cases = [
            (SpringParams::new(250.0, 8.0, 1.0), SpringRegime::UnderDamped),
            (SpringParams::critically_damped(250.0, 1.0), SpringRegime::CriticallyDamped),
            (SpringParams::new(250.0, 50.0, 1.0), SpringRegime::OverDamped),
        ];

        for (params, expected_regime) in cases {
            let mut single_shot = SpringState::new(0.0, 100.0, 15.0, params);
            let mut multi_step = SpringState::new(0.0, 100.0, 15.0, params);
            assert_eq!(single_shot.regime(), expected_regime);

            single_shot.step(0.25);
            for _ in 0..30 {
                multi_step.step(0.25 / 30.0);
            }
            assert!(
                (single_shot.value - multi_step.value).abs() < 1e-3,
                "trajectory mismatch for {expected_regime:?}: {} vs {}",
                single_shot.value,
                multi_step.value
            );
            assert!(
                (single_shot.velocity - multi_step.velocity).abs() < 1e-2,
                "velocity mismatch for {expected_regime:?}: {} vs {}",
                single_shot.velocity,
                multi_step.velocity
            );
        }
    }

    #[test]
    fn interruptible_retargeting_preserves_position_and_velocity() {
        let params = SpringParams::new(300.0, 22.0, 1.0);
        let mut spring = SpringState::new(0.0, 100.0, 0.0, params);

        for _ in 0..10 {
            spring.step(1.0 / 120.0);
        }
        let pos_before = spring.value;
        let vel_before = spring.velocity;
        assert!(vel_before > 10.0);

        // Retarget mid-flight back to 0.0: position and velocity must not snap.
        spring.retarget(0.0);
        assert_eq!(spring.value, pos_before);
        assert_eq!(spring.velocity, vel_before);
        assert!(!spring.is_settled());

        // First sub-step continues smoothly in the direction of existing velocity before turning around.
        let pos_after_tiny = spring.step(0.0005);
        assert!(pos_after_tiny > pos_before);

        // Converges cleanly to new target 0.0.
        for _ in 0..300 {
            spring.step(1.0 / 120.0);
        }
        assert!(spring.is_settled());
        assert_eq!(spring.value, 0.0);
        assert_eq!(spring.velocity, 0.0);
    }

    #[test]
    fn from_duration_ms_and_estimated_settling_sec_match() {
        let params = SpringParams::from_duration_ms(250.0, 1.0, 1.0);
        let est = params.estimated_settling_sec();
        assert!(
            (est - 0.25).abs() <= 0.025,
            "expected ~0.25s settling time, got {est}"
        );
        let mut spring = SpringState::new(0.0, 1.0, 0.0, params);
        spring.step(0.25);
        assert!(
            spring.value > 0.98,
            "expected > 0.98 convergence at 0.25s, got {}",
            spring.value
        );
    }
}
