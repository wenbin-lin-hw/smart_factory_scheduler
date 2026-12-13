"""Launch one isolated Webots run with the current Python interpreter."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
SUPERVISOR = ROOT / "controllers" / "factory_supervisor"
if str(SUPERVISOR) not in sys.path:
    sys.path.insert(0, str(SUPERVISOR))

from config import SCENARIOS, TIMESTEP
from schedulers import SUPPORTED_SCHEDULERS as SCHEDULER_TYPES

ROBOT_CONTROLLER = ROOT / "controllers" / "robot_controller" / "robot_controller.py"
SUPERVISOR_CONTROLLER = SUPERVISOR / "factory_supervisor.py"
WORLD_FILE = ROOT / "worlds" / "smart_factory.wbt"
_EXTERNAL_WEBOTS_START_LOCK = threading.Lock()


def default_webots() -> Path:
    home = Path(os.environ.get("WEBOTS_HOME", r"C:\Program Files\Webots"))
    for candidate in (home / "msys64/mingw64/bin/webots.exe", home / "webots",
                      home / "Contents/MacOS/webots"):
        if candidate.is_file():
            return candidate
    return Path(shutil.which("webots") or "webots")


def _tail(path: str, limit: int = 4000) -> str:
    """Read a bounded diagnostic tail without failing error handling."""
    try:
        with open(path, 'rb') as handle:
            handle.seek(max(0, os.fstat(handle.fileno()).st_size - limit))
            return handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def _allocate_loopback_port() -> int:
    """Reserve an available TCP port for one Webots process."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(('127.0.0.1', 0))
        return int(probe.getsockname()[1])


def _find_webots_home(webots_path: str) -> str:
    """Find WEBOTS_HOME from either an executable path or PATH command."""
    executable = shutil.which(webots_path) or webots_path
    resolved = Path(executable).resolve()
    for candidate in resolved.parents:
        if (candidate / 'lib' / 'controller' / 'python').is_dir():
            return str(candidate)
    raise RuntimeError(
        f"Cannot locate Webots controller libraries from {webots_path!r}")


def _make_external_world(output_path: str) -> str:
    """Create a launch-only world using Webots external controllers.

    Only controller process ownership changes. Physics, sensors, nodes and all
    controller code remain identical to the production world.
    """
    with open(WORLD_FILE, 'r', encoding='utf-8') as handle:
        world = handle.read()
    robot_marker = 'controller "robot_controller"'
    supervisor_marker = 'controller "factory_supervisor"'
    expected_robots = max(int(cfg['num_robots']) for cfg in SCENARIOS.values())
    if (world.count(robot_marker) != expected_robots or world.count(
            supervisor_marker) != 1):
        raise RuntimeError(
            "Cannot build external-controller world: unexpected controller "
            "declarations in smart_factory.wbt")
    world = world.replace(robot_marker, 'controller "<extern>"')
    world = world.replace(supervisor_marker, 'controller "<extern>"')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8', newline='\n') as handle:
        handle.write(world)
    return output_path


def _stop_process(process: subprocess.Popen) -> None:
    """Stop one known child process and its Windows descendants."""
    if process.poll() is not None:
        return
    if os.name == 'nt':
        subprocess.run(
            ['taskkill', '/PID', str(process.pid), '/T', '/F'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()


def _wait_for_process_text(process: subprocess.Popen, log_path: str,
                           needle: str, timeout: float) -> bool:
    """Wait for an unbuffered controller readiness message."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if needle in _tail(log_path, limit=20000):
            return True
        if process.poll() is not None:
            return False
        time.sleep(0.1)
    return False


def _run_webots_with_external_controllers(
        webots_path: str, scenario: str, env: dict,
        wall_timeout: float) -> bool:
    """Run Webots physics with controller processes connected over TCP.

    Some managed Windows environments permit Webots itself but deny child
    process creation and local named pipes. Webots' supported external TCP
    mode preserves the exact controllers and world while avoiding both host
    restrictions.
    """
    runtime_dir = os.path.join(
        os.path.abspath(env["SMART_FACTORY_RESULTS_DIR"]),
        '.webots_runtime')
    os.makedirs(runtime_dir, exist_ok=True)
    run_token = f"{os.getpid()}_{time.time_ns()}"
    external_world = _make_external_world(os.path.join(
        runtime_dir, f'smart_factory_extern_{run_token}.wbt'))
    webots_log_path = os.path.join(runtime_dir, f'webots_{run_token}.log')
    webots_process = None
    controller_processes = []
    open_logs = []
    try:
        webots_log = open(
            webots_log_path, 'w', encoding='utf-8', errors='replace')
        open_logs.append(webots_log)
        # Serialize only the short bind/startup window.  Once the external
        # server owns its port, independent Webots simulations can run in
        # parallel without changing their controller or physics logic.
        with _EXTERNAL_WEBOTS_START_LOCK:
            port = _allocate_loopback_port()
            command = [
                webots_path, '--batch', '--mode=fast', '--minimize',
                '--no-rendering', '--extern-urls', f'--port={port}',
            ]
            command.append(external_world)
            webots_process = subprocess.Popen(
                command, cwd=ROOT, env=env,
                stdout=webots_log, stderr=subprocess.STDOUT, text=True,
            )
            # Webots buffers --extern-urls when stdout is a regular file, so
            # a log marker cannot be used as a readiness signal. Connecting
            # while the world is still loading can leave R2023b external
            # controllers pending indefinitely.
            startup_delay = float(env.get(
                'SMART_FACTORY_WEBOTS_STARTUP_DELAY', '3.0'))
            time.sleep(max(0.0, min(startup_delay, 30.0)))
        if webots_process.poll() is not None:
            print("Webots exited before its external-controller server "
                  f"started (code {webots_process.returncode}).")
            print(_tail(webots_log_path))
            return False

        webots_home = _find_webots_home(webots_path)
        controller_python = os.path.join(
            webots_home, 'lib', 'controller', 'python')
        base_controller_env = env.copy()
        existing_pythonpath = base_controller_env.get('PYTHONPATH', '')
        base_controller_env['WEBOTS_HOME'] = webots_home
        base_controller_env['PYTHONPATH'] = os.pathsep.join(
            value for value in (controller_python, existing_pythonpath)
            if value)
        base_controller_env['PYTHONIOENCODING'] = 'utf-8'
        base_controller_env['PYTHONUNBUFFERED'] = '1'

        def start_controller(name, controller_path):
            controller_env = base_controller_env.copy()
            controller_env['WEBOTS_CONTROLLER_URL'] = (
                f'tcp://127.0.0.1:{port}/{name}')
            controller_log_path = os.path.join(
                runtime_dir, f'{name}_{run_token}.log')
            controller_log = open(
                controller_log_path, 'w', encoding='utf-8', errors='replace')
            open_logs.append(controller_log)
            controller_processes.append((
                name,
                controller_log_path,
                subprocess.Popen(
                    [sys.executable, controller_path], cwd=ROOT,
                    env=controller_env, stdout=controller_log,
                    stderr=subprocess.STDOUT, text=True,
                ),
            ))
            return controller_processes[-1]

        # R2023b can deadlock world loading when a supervisor that removes
        # surplus robots races all robot connections. Establish one robot,
        # let the supervisor apply the A/B/C scene-tree count, then attach the
        # remaining active fleet. This is launch orchestration only; every
        # controller still executes the production source unchanged.
        name, log_path, process = start_controller(
            'robot_1', ROBOT_CONTROLLER)
        if not _wait_for_process_text(
                process, log_path, '[Robot 1] Initialized', timeout=45.0):
            print("robot_1 did not complete the Webots startup handshake:\n"
                  f"{_tail(log_path)}")
            return False

        name, log_path, process = start_controller(
            'factory_supervisor', SUPERVISOR_CONTROLLER)
        if not _wait_for_process_text(
                process, log_path, '[Supervisor] Initialized', timeout=45.0):
            print("factory_supervisor did not initialize the scenario:\n"
                  f"{_tail(log_path)}")
            return False

        for robot_id in range(
                2, int(SCENARIOS[scenario]['num_robots']) + 1):
            start_controller(f'robot_{robot_id}', ROBOT_CONTROLLER)

        deadline = time.monotonic() + wall_timeout
        return_code = None
        while time.monotonic() < deadline:
            return_code = webots_process.poll()
            if return_code is not None:
                break
            early_exit = next((
                (name, log_path, process.returncode)
                for name, log_path, process in controller_processes
                if process.poll() not in (None, 0)
            ), None)
            if early_exit is not None:
                name, log_path, controller_return_code = early_exit
                print(f"Controller {name} exited before Webots completed "
                      f"(code {controller_return_code}):\n{_tail(log_path)}")
                return False
            time.sleep(0.1)
        if return_code is None:
            print("WARNING: Webots simulation exceeded its dynamic wall-clock "
                  f"timeout ({wall_timeout:.0f}s) before completing!")
            return False

        failed_controllers = []
        for name, log_path, process in controller_processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                _stop_process(process)
            log_tail = _tail(log_path)
            if process.returncode not in (0, None) or 'Traceback (' in log_tail:
                failed_controllers.append((name, process.returncode, log_tail))
        if failed_controllers:
            for name, return_code_value, log_tail in failed_controllers:
                print(f"Controller {name} failed ({return_code_value}):\n"
                      f"{log_tail}")
            return False
        if return_code != 0:
            print(f"Webots exited with code {return_code}:\n"
                  f"{_tail(webots_log_path)}")
            return False
        return True
    finally:
        for _name, _log_path, process in controller_processes:
            _stop_process(process)
        if webots_process is not None:
            _stop_process(webots_process)
        for handle in open_logs:
            handle.close()
        try:
            os.remove(external_world)
        except OSError:
            pass


def run_single_experiment(scenario: str, scheduler: str, seed: int, *,
                          webots_path=None, model_path=None, extra_env=None,
                          results_dir=None) -> dict:
    """Fail if the simulator fails or returns a different policy or episode."""
    if scenario not in SCENARIOS or scheduler not in SCHEDULER_TYPES:
        raise ValueError(f"Unknown scenario or scheduler: {scenario}/{scheduler}")
    if scheduler in ("FCFS", "NearestNeighbour"):
        if model_path:
            raise ValueError(f"{scheduler} does not use a model")
    else:
        if not model_path or not Path(model_path).is_file():
            raise FileNotFoundError(f"{scheduler} requires a model file: {model_path}")
    executable = str(webots_path or default_webots())
    _find_webots_home(executable)
    destination = Path(results_dir or ROOT / "results" / "webots").resolve()
    destination.mkdir(parents=True, exist_ok=True)
    # A private directory makes it impossible to reuse a stale result after
    # a launcher or controller failure, even with identical scenario and seed.
    run = Path(tempfile.mkdtemp(prefix=f"{scenario}_{scheduler}_{seed}_", dir=destination))
    env = os.environ.copy()
    for key in ("MODEL_PATH", "SMART_FACTORY_TASK_MANIFEST",
                "SMART_FACTORY_UTILITY_SCORE_CONFIG_PATH",
                "SMART_FACTORY_PHYSICAL_FINE_TUNE", "SMART_FACTORY_GRAPH_PPO_FINE_TUNE",
                "SMART_FACTORY_FINE_TUNE_OBJECTIVE", "SMART_FACTORY_FINE_TUNE_ALGORITHM",
                "SMART_FACTORY_SARSA_TRAINING", "SMART_FACTORY_SARSA_V4_TRAINING",
                "SMART_FACTORY_SARSA_OUTPUT_MODEL", "SMART_FACTORY_SARSA_V4_OUTPUT_MODEL"):
        env.pop(key, None)
    env.update(extra_env or {})
    env.update(SMART_FACTORY_RESULTS_DIR=str(run), SCENARIO=scenario,
               SCHEDULER=scheduler, SEED=str(seed), SMART_FACTORY_AUTO_STOP="1")
    if model_path:
        env["MODEL_PATH"] = str(Path(model_path).resolve())
    duration = float(env.get("SMART_FACTORY_SIM_DURATION", "1800"))
    timeout = float(env.get("SMART_FACTORY_WEBOTS_WALL_TIMEOUT_SECONDS", 2 * duration + 120))
    if any(not math.isfinite(v) or v <= 0 for v in (duration, timeout)):
        raise ValueError("Duration and timeout must be positive finite numbers")
    print(f"[WEBOTS] {scheduler} {scenario} seed={seed} {duration:g}s -> {run}", flush=True)
    if not _run_webots_with_external_controllers(
            executable, scenario, env, timeout):
        raise RuntimeError(f"Webots run failed. See {run / '.webots_runtime'}")
    files = list(run.glob("experiment_*.json"))
    if len(files) != 1:
        raise RuntimeError(f"Expected one new result under {run}, found {len(files)}")
    result = json.loads(files[0].read_text(encoding="utf-8"))
    info = result["experiment_info"]
    if (info["runtime_mode"] != "webots" or info["scheduler"] != scheduler
            or info["scenario"] != scenario or info["seed"] != seed
            or not math.isclose(info["sim_duration"], duration, abs_tol=TIMESTEP / 1000)):
        raise RuntimeError(f"Unexpected Webots experiment identity: {info}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--webots", type=Path, default=default_webots())
    parser.add_argument("--scheduler", choices=SCHEDULER_TYPES, default="FCFS")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--scenario", choices=SCENARIOS, default="A")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--duration", type=float, default=60, help="Simulation seconds")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "webots")
    args = parser.parse_args()
    result = run_single_experiment(
        args.scenario, args.scheduler, args.seed, webots_path=args.webots,
        model_path=args.model, results_dir=args.output_dir,
        extra_env={"SMART_FACTORY_SIM_DURATION": str(args.duration)})
    print(json.dumps(result["summary_metrics"], indent=2))


if __name__ == "__main__":
    main()
