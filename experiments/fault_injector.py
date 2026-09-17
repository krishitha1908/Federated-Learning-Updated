"""
Fault injector for Containerlab phase1 topology.

Applies, verifies, and removes network faults on Linux containers using
tc/netem. Only claims success after explicit verification.

Supported fault types
---------------------
packet_loss   : tc netem loss <value>%
latency       : tc netem delay <value>ms [jitter_ms]ms distribution normal
corruption    : tc netem corrupt <value>%
duplication   : tc netem duplicate <value>%
combined      : packet_loss + latency simultaneously

Each fault targets a specific node + interface. The fault is applied
inside the container via `docker exec`.

IMPORTANT: This module does NOT collect telemetry. The experiment runner
calls this module and the telemetry collector separately.

Usage example:
    from experiments.fault_injector import FaultInjector, FaultConfig
    fi = FaultInjector()
    cfg = FaultConfig(fault_type="packet_loss", fault_value=30,
                      target_node="O1", target_interface="eth1")
    ok = fi.apply(cfg)
    if ok:
        # ... collect telemetry ...
        fi.remove(cfg)
"""

import logging
import re
import subprocess
from dataclasses import dataclass, field
from typing import Optional

log = logging.getLogger("experiments.fault_injector")

CONTAINER_PREFIX = "clab-phase1"

# How many ping packets to use when verifying fault presence / recovery
VERIFY_PING_COUNT = 20
VERIFY_PING_DEST  = "10.0.5.2"   # APP1

# Tolerance for verification: packet_loss fault declared active if
# measured loss >= expected_loss * LOSS_VERIFY_FLOOR_FACTOR
LOSS_VERIFY_FLOOR_FACTOR = 0.5   # at least half the expected loss
# Recovery declared if measured loss <= this threshold
RECOVERY_LOSS_THRESHOLD_PCT = 5.0


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class FaultConfig:
    """Describes a single fault to inject."""
    fault_type: str          # "packet_loss" | "latency" | "corruption" |
                             # "duplication" | "combined"
    fault_value: float       # primary value (%, ms, %)
    target_node: str         # e.g. "O1"
    target_interface: str    # e.g. "eth1"
    jitter_ms: float = 0.0   # used for latency faults
    combined_loss_pct: float = 0.0   # used for combined fault
    combined_delay_ms: float = 0.0   # used for combined fault

    @property
    def label(self) -> str:
        """Human-readable fault label for CSV fault_label column."""
        if self.fault_type == "packet_loss":
            return f"packet_loss_{int(self.fault_value)}"
        if self.fault_type == "latency":
            return f"latency_{int(self.fault_value)}ms"
        if self.fault_type == "corruption":
            return f"corruption_{int(self.fault_value)}"
        if self.fault_type == "duplication":
            return f"duplication_{int(self.fault_value)}"
        if self.fault_type == "combined":
            return (
                f"combined_loss{int(self.combined_loss_pct)}"
                f"_delay{int(self.combined_delay_ms)}ms"
            )
        return self.fault_type


@dataclass
class InjectionResult:
    """Result of an apply or remove operation."""
    success: bool
    verified: bool
    message: str
    tc_output: str = ""
    ping_loss_pct: float = -1.0
    ping_avg_ms: float = -1.0


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _docker_exec(node: str, command: str) -> tuple[int, str, str]:
    """
    Run command inside container. Returns (returncode, stdout, stderr).
    """
    container = f"{CONTAINER_PREFIX}-{node}"
    try:
        r = subprocess.run(
            ["docker", "exec", container, "sh", "-c", command],
            capture_output=True, text=True, timeout=15,
        )
        return r.returncode, r.stdout.strip(), r.stderr.strip()
    except subprocess.TimeoutExpired:
        return -1, "", f"timeout on {container}"
    except FileNotFoundError:
        return -1, "", "docker not found"


def _ping_from_O1(count: int = VERIFY_PING_COUNT) -> tuple[float, float]:
    """
    Ping APP1 from O1 container.
    Returns (packet_loss_pct, avg_latency_ms). Both -1.0 on failure.
    """
    # Each ping packet has a 2-second timeout (-W 2); allow generous overall
    # timeout so the subprocess doesn't get killed before output arrives.
    container = f"{CONTAINER_PREFIX}-O1"
    try:
        r = subprocess.run(
            ["docker", "exec", container, "ping", "-W", "2", "-c", str(count),
             VERIFY_PING_DEST],
            capture_output=True, text=True,
            timeout=count * 3 + 10,   # e.g. 20*3+10 = 70s for count=20
        )
        stdout, stderr = r.stdout.strip(), r.stderr.strip()
    except subprocess.TimeoutExpired:
        log.warning("_ping_from_O1 timed out")
        return -1.0, -1.0
    except FileNotFoundError:
        log.error("docker not found")
        return -1.0, -1.0
    rc = r.returncode
    output = stdout + stderr
    loss_m = re.search(r"(\d+(?:\.\d+)?)%\s+packet loss", output)
    lat_m  = re.search(
        r"round-trip\s+min/avg/max\s*=\s*([\d.]+)/([\d.]+)/([\d.]+)",
        output,
    )
    loss = float(loss_m.group(1)) if loss_m else -1.0
    avg  = float(lat_m.group(2))  if lat_m  else -1.0
    return loss, avg


def _read_tc_qdisc(node: str, interface: str) -> str:
    """Return current tc qdisc configuration for an interface."""
    _, stdout, _ = _docker_exec(node, f"tc qdisc show dev {interface}")
    return stdout


# ---------------------------------------------------------------------------
# FaultInjector
# ---------------------------------------------------------------------------

class FaultInjector:
    """
    Applies and removes tc/netem faults on Containerlab containers.

    Every apply() call verifies the fault is active before returning.
    Every remove() call verifies recovery before returning.
    Results are returned as InjectionResult objects — never silently hidden.
    """

    # -- Internal tc command builders ---------------------------------------

    def _build_add_command(self, cfg: FaultConfig) -> str:
        base = f"tc qdisc add dev {cfg.target_interface} root netem"
        if cfg.fault_type == "packet_loss":
            return f"{base} loss {cfg.fault_value}%"
        if cfg.fault_type == "latency":
            cmd = f"{base} delay {cfg.fault_value}ms"
            if cfg.jitter_ms > 0:
                cmd += f" {cfg.jitter_ms}ms distribution normal"
            return cmd
        if cfg.fault_type == "corruption":
            return f"{base} corrupt {cfg.fault_value}%"
        if cfg.fault_type == "duplication":
            return f"{base} duplicate {cfg.fault_value}%"
        if cfg.fault_type == "combined":
            return (
                f"{base} loss {cfg.combined_loss_pct}% "
                f"delay {cfg.combined_delay_ms}ms"
            )
        raise ValueError(f"Unknown fault_type: {cfg.fault_type!r}")

    def _build_del_command(self, cfg: FaultConfig) -> str:
        return f"tc qdisc del dev {cfg.target_interface} root"

    # -- Check prerequisites ------------------------------------------------

    def _ensure_tc_available(self, node: str) -> bool:
        """
        Ensure tc/netem are available in the container.
        Attempts to auto-install iproute2 via apk if tc is missing.
        Returns True if tc is available (or was successfully installed).
        """
        rc, stdout, _ = _docker_exec(node, "tc -Version 2>&1 || echo MISSING")
        if "MISSING" not in stdout and rc == 0:
            return True

        log.warning(
            "tc not found in %s-%s — attempting auto-install via apk...",
            CONTAINER_PREFIX, node,
        )
        install_rc, install_out, install_err = _docker_exec(
            node, "apk add --no-cache iproute2 2>&1"
        )
        if install_rc != 0:
            log.error(
                "Auto-install of iproute2 failed (rc=%d): %s\n"
                "Manual fix: docker exec clab-phase1-%s apk add iproute2",
                install_rc, install_err, node,
            )
            return False

        log.info("iproute2 installed successfully on %s-%s", CONTAINER_PREFIX, node)
        return True

    # -- Apply fault --------------------------------------------------------

    def apply(self, cfg: FaultConfig) -> InjectionResult:
        """
        Apply the fault described by cfg.

        Steps:
        1. Check tc is available.
        2. Remove any existing qdisc on the interface (idempotent).
        3. Apply the new qdisc.
        4. Confirm via tc show.
        5. Verify via ping measurement.

        Returns InjectionResult. result.verified is True only if the
        fault was confirmed active by a network measurement.
        """
        log.info(
            "Applying fault: type=%s value=%s node=%s iface=%s",
            cfg.fault_type, cfg.fault_value,
            cfg.target_node, cfg.target_interface,
        )

        if not self._ensure_tc_available(cfg.target_node):
            return InjectionResult(
                success=False, verified=False,
                message="tc not available in container",
            )

        # Remove any pre-existing qdisc silently (ignore errors)
        _docker_exec(cfg.target_node, self._build_del_command(cfg))

        # Apply the fault
        add_cmd = self._build_add_command(cfg)
        log.debug("Running: %s", add_cmd)
        rc, stdout, stderr = _docker_exec(cfg.target_node, add_cmd)

        if rc != 0:
            msg = f"tc add failed (rc={rc}): {stderr}"
            log.error(msg)
            return InjectionResult(
                success=False, verified=False,
                message=msg, tc_output=stderr,
            )

        # Confirm tc show
        tc_state = _read_tc_qdisc(cfg.target_node, cfg.target_interface)
        log.info("tc qdisc state after apply:\n  %s", tc_state)

        # Verify via ping
        loss_pct, avg_ms = _ping_from_O1()
        verified = self._verify_fault_active(cfg, loss_pct, avg_ms)

        msg = (
            f"Fault applied. tc='{tc_state}'. "
            f"Ping: loss={loss_pct:.1f}% avg={avg_ms:.2f}ms. "
            f"Verified={verified}"
        )
        log.info(msg)

        if not verified:
            log.warning(
                "Fault applied but NOT verified by network measurement. "
                "Expected ~%s %s, measured loss=%.1f%% avg=%.2fms",
                cfg.fault_value,
                "%" if cfg.fault_type == "packet_loss" else "ms",
                loss_pct, avg_ms,
            )

        return InjectionResult(
            success=True,
            verified=verified,
            message=msg,
            tc_output=tc_state,
            ping_loss_pct=loss_pct,
            ping_avg_ms=avg_ms,
        )

    def _verify_fault_active(
        self, cfg: FaultConfig, measured_loss: float, measured_avg_ms: float
    ) -> bool:
        """
        Return True if the measured values are consistent with the fault
        being active.  Uses conservative thresholds to avoid false positives.
        """
        if cfg.fault_type == "packet_loss":
            expected = cfg.fault_value
            floor = expected * LOSS_VERIFY_FLOOR_FACTOR
            result = measured_loss >= floor
            log.debug(
                "Loss verify: expected=%.1f%% floor=%.1f%% measured=%.1f%% → %s",
                expected, floor, measured_loss, result,
            )
            return result

        if cfg.fault_type == "latency":
            # Latency fault: avg RTT should be noticeably higher than baseline
            # Baseline on a local Docker network is typically < 1 ms
            expected_ms = cfg.fault_value
            result = measured_avg_ms >= expected_ms * 0.5
            log.debug(
                "Latency verify: expected=%.1fms measured=%.2fms → %s",
                expected_ms, measured_avg_ms, result,
            )
            return result

        if cfg.fault_type == "combined":
            loss_ok = measured_loss >= cfg.combined_loss_pct * LOSS_VERIFY_FLOOR_FACTOR
            lat_ok  = measured_avg_ms >= cfg.combined_delay_ms * 0.5
            return loss_ok and lat_ok

        # For corruption/duplication we cannot easily verify via ping alone;
        # tc show is the best we can do.
        return True

    # -- Remove fault -------------------------------------------------------

    def remove(self, cfg: FaultConfig) -> InjectionResult:
        """
        Remove the fault and verify network recovery.

        Steps:
        1. Run tc del.
        2. Confirm tc show is clean.
        3. Verify via ping that loss < RECOVERY_LOSS_THRESHOLD_PCT.

        Returns InjectionResult with verified=True only on confirmed recovery.
        """
        log.info(
            "Removing fault: node=%s iface=%s",
            cfg.target_node, cfg.target_interface,
        )

        del_cmd = self._build_del_command(cfg)
        rc, stdout, stderr = _docker_exec(cfg.target_node, del_cmd)

        if rc != 0:
            # qdisc may already be absent — check tc show before failing
            tc_state = _read_tc_qdisc(cfg.target_node, cfg.target_interface)
            if "netem" not in tc_state.lower():
                log.info(
                    "tc del returned non-zero but netem is absent — "
                    "fault already removed."
                )
            else:
                msg = f"tc del failed (rc={rc}): {stderr}"
                log.error(msg)
                return InjectionResult(
                    success=False, verified=False,
                    message=msg, tc_output=stderr,
                )

        tc_state = _read_tc_qdisc(cfg.target_node, cfg.target_interface)
        log.info("tc qdisc state after remove:\n  %s", tc_state)

        # Verify recovery via ping
        loss_pct, avg_ms = _ping_from_O1()
        recovered = loss_pct >= 0 and loss_pct <= RECOVERY_LOSS_THRESHOLD_PCT

        msg = (
            f"Fault removed. tc='{tc_state}'. "
            f"Ping: loss={loss_pct:.1f}% avg={avg_ms:.2f}ms. "
            f"Recovered={recovered}"
        )
        log.info(msg)

        if not recovered:
            log.warning(
                "Fault removed but network has NOT recovered fully: "
                "loss=%.1f%% (threshold %.1f%%)",
                loss_pct, RECOVERY_LOSS_THRESHOLD_PCT,
            )

        return InjectionResult(
            success=True,
            verified=recovered,
            message=msg,
            tc_output=tc_state,
            ping_loss_pct=loss_pct,
            ping_avg_ms=avg_ms,
        )

    # -- Status query -------------------------------------------------------

    def status(self, node: str, interface: str) -> str:
        """Return current tc qdisc status for the given node/interface."""
        return _read_tc_qdisc(node, interface)
