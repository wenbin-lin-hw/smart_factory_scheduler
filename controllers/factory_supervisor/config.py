"""
Configuration for Smart Factory Multi-Robot Coordination Simulation.
All factory layout, robot, scheduling, and experiment parameters.
"""

import math
import os

# SIMULATION PARAMETERS
TIMESTEP = 16          # Webots basic time step in ms
SIM_DURATION = float(os.environ.get("SMART_FACTORY_SIM_DURATION", "1800.0"))
# A duration is an automatic stop condition only for scripted experiments.
# Opening the world directly in the Webots GUI is interactive and must keep
# running until the user stops it.  Batch launchers set this flag explicitly.
AUTO_STOP_SIMULATION = os.environ.get(
    "SMART_FACTORY_AUTO_STOP", "0").strip().lower() in {"1", "true", "yes"}
# Runtime RHCR currently produces a read-only CBS candidate that is not
# transactionally dispatched to robots.  On an eight-robot scene the
# combinatorial CBS search can block Webots' synchronous controller loop for
# minutes, so keep it opt-in until candidate adoption is implemented.
ENABLE_RUNTIME_RHCR = os.environ.get(
    "SMART_FACTORY_ENABLE_RHCR", "0").strip().lower() in {"1", "true", "yes"}
# Production navigation is coordinated as one rolling space-time plan.  The
# legacy per-robot repair stack remains available only for A/B diagnostics.
ENABLE_JOINT_RUNTIME = os.environ.get(
    "SMART_FACTORY_ENABLE_JOINT_RUNTIME", "1"
).strip().lower() in {"1", "true", "yes"}
# The group speed optimizer remains available for controlled experiments, but
# repeated Webots validation showed throughput and replan regressions when it
# was enabled in the synchronous runtime loop. Keep the stable pairwise
# predictor as the production default until a kinematic/DWA-aware joint model
# is available.
ENABLE_PROACTIVE_JOINT_SPEED = os.environ.get(
    "SMART_FACTORY_ENABLE_JOINT_SPEED", "0"
).strip().lower() in {"1", "true", "yes"}
# The legacy 1.5-second interlock state machine overlaps the progress monitor
# and can misclassify robots waiting for a reached-goal packet as deadlocked.
# Keep the deterministic coordinator monitor plus 3s/10s recovery enabled;
# expose the legacy layer only for controlled comparison experiments.
ENABLE_LEGACY_INTERLOCK_RECOVERY = os.environ.get(
    "SMART_FACTORY_ENABLE_LEGACY_INTERLOCK", "0"
).strip().lower() in {"1", "true", "yes"}
# Moving Webots nodes hides coordination failures and is not physically
# deployable. Keep teleport-style recovery available only for diagnostics;
# formal experiments use planned retreat/replan recovery by default.
ENABLE_NONPHYSICAL_RECOVERY = os.environ.get(
    "SMART_FACTORY_ENABLE_NONPHYSICAL_RECOVERY", "0"
).strip().lower() in {"1", "true", "yes"}
# Deterministic priority-yield state machine used by joint runtime.  The
# legacy path is preserved when disabled so controlled A/B experiments can
# compare the new yield -> wait-for-clear -> resume loop against the existing
# head-on yield heuristic.
ENABLE_PRIORITY_YIELD_RESUME = os.environ.get(
    "SMART_FACTORY_ENABLE_PRIORITY_YIELD_RESUME", "0"
).strip().lower() in {"1", "true", "yes"}
YIELD_PREDICTION_HORIZON = 10.0
YIELD_PREDICTION_DT = 0.5
YIELD_RESUME_MIN_CLEARANCE = 1.00
YIELD_RESUME_HORIZON = 4.0
YIELD_RESUME_TIMEOUT = 10.0
YIELD_STANDOFF_SETTLE_SECONDS = 1.5
# Supervisor cadence controls. The logic is unchanged; these only change how
# often a few expensive bookkeeping scans run in wall-clock time.
JOINT_WATCHDOG_INTERVAL = float(os.environ.get(
    "SMART_FACTORY_JOINT_WATCHDOG_INTERVAL", "0.5"))
RESERVATION_REFRESH_INTERVAL = float(os.environ.get(
    "SMART_FACTORY_RESERVATION_REFRESH_INTERVAL", "1.0"))
NUM_REPEATS = 5        # Number of runs per experiment with different seeds

# FACTORY LAYOUT
# Webots ENU coordinate system:
# All location dictionaries below store (x, y) on the floor plane.
# Locations are *robot approach points* (where the robot stops to
# pickup/deliver), NOT the physical centres of workstation tables or
# shelves. Approach points are offset from the physical object so the
# robot's bounding box (radius 0.18 m) does not collide with it.
# Physical objects in the Webots world (.wbt) — for reference only:
#   Workstation tables: 2.0 x 1.5 x 0.8 m at y=±5  (front edge at y=±4.25)
#   Shelves:            1.0 x 2.0 x 1.0 m at y=0   (edges at y=±1)

# Workstation approach points (robot stops here to pickup/deliver)
WORKSTATIONS = {
    "WS1": (-6.0, 3.5),   # Line A, Left   (table at y=+5)
    "WS2": (0.0, 3.5),    # Line A, Center
    "WS3": (6.0, 3.5),    # Line A, Right
    "WS4": (-6.0, -3.5),  # Line B, Left   (table at y=-5)
    "WS5": (0.0, -3.5),   # Line B, Center
    "WS6": (6.0, -3.5),   # Line B, Right
}

# Storage area approach points (robot stops here next to a shelf)
STORAGE_AREAS = {
    "S1": (-3.0, 1.5),    # North side of shelf 1
    "S2": (-1.0, 1.5),    # North side of shelf 2
    "S3": (1.0, 1.5),     # North side of shelf 3
    "S4": (3.0, 1.5),     # North side of shelf 4
    "S5": (-3.0, -1.5),   # South side of shelf 1
    "S6": (-1.0, -1.5),   # South side of shelf 2
    "S7": (1.0, -1.5),    # South side of shelf 3
    "S8": (3.0, -1.5),    # South side of shelf 4
}

# Charging station positions (match Webots .wbt exactly)
CHARGING_STATIONS = {
    "CS1": (-8.5, 0.0),   # Left side
    "CS2": (8.5, 0.0),    # Right side
}

# Parking positions match the ROBOT_N translations in smart_factory.wbt.
PARKING_SPOTS = {
    # These are startup positions; idle relocation uses REST_NODES.
    1: (-4.0,  3.0),  # ROBOT_1 → N2  (north corridor west)
    2: (-4.0, -3.0),  # ROBOT_2 → N12 (south corridor west)
    3: ( 4.0,  3.0),  # ROBOT_3 → N4  (north corridor east)
    4: ( 4.0, -3.0),  # ROBOT_4 → N14 (south corridor east)
    5: (-7.0,  0.0),  # ROBOT_5 → N6  (west vertical aisle)
    6: ( 7.0,  0.0),  # ROBOT_6 → N10 (east vertical aisle)
    7: (-8.5,  1.2),  # ROBOT_7 → near CS1, clear of north workstations
    8: ( 8.5, -1.2),  # ROBOT_8 → near CS2, clear of south workstations
}

# Initial yaw values mirror the corresponding Robot rotations in the world.
PARKING_HEADINGS = {
    1: 0.0,
    2: 0.0,
    3: 3.14159,
    4: 3.14159,
    5: 1.5708,
    6: -1.5708,
    7: 0.0,
    8: 3.14159,
}

# Non-dock nodes used to move idle robots away from task locations.
REST_NODES = [
    "N2",      # (-4, 3)  north corridor mid-west
    "N3",      # ( 0, 3)  north corridor centre (between WS1/WS2)
    "N4",      # ( 4, 3)  north corridor mid-east
    "N6",      # (-7, 0)  west vertical aisle
    "N10",     # ( 7, 0)  east vertical aisle
    "N12",     # (-4, -3) south corridor mid-west
    "N13",     # ( 0, -3) south corridor centre (between WS4/WS5)
    "N14",     # ( 4, -3) south corridor mid-east
    "SA_N5",   # ( 4, 1.5) NE storage aisle end
    "SA_S5",   # ( 4, -1.5) SE storage aisle end
]

# All task-relevant locations (for pickup/delivery)
ALL_LOCATIONS = {}
ALL_LOCATIONS.update(WORKSTATIONS)
ALL_LOCATIONS.update(STORAGE_AREAS)

# The y=0 centre line is occupied by shelves, so north/south traffic uses
# the storage-aisle rows at y=±1.5.
WAYPOINTS = {
    # Top horizontal corridor (free of obstacles)
    "N1":  (-7.0,  3.0),
    "N2":  (-4.0,  3.0),
    "N3":  ( 0.0,  3.0),
    "N4":  ( 4.0,  3.0),
    "N5":  ( 7.0,  3.0),
    # Outer middle waypoints (only at factory edges, where there are no shelves)
    "N6":  (-7.0,  0.0),
    "N10": ( 7.0,  0.0),
    # Bottom horizontal corridor (free of obstacles)
    "N11": (-7.0, -3.0),
    "N12": (-4.0, -3.0),
    "N13": ( 0.0, -3.0),
    "N14": ( 4.0, -3.0),
    "N15": ( 7.0, -3.0),
    # North storage aisle (y=+1.5) — sits in the gap between shelves and top corridor
    "SA_N1": (-4.0,  1.5),  # west of shelf_1
    "SA_N2": (-2.0,  1.5),  # between shelf_1 and shelf_2
    "SA_N3": ( 0.0,  1.5),  # between shelf_2 and shelf_3
    "SA_N4": ( 2.0,  1.5),  # between shelf_3 and shelf_4
    "SA_N5": ( 4.0,  1.5),  # east of shelf_4
    # South storage aisle (y=-1.5) — mirror of the above
    "SA_S1": (-4.0, -1.5),
    "SA_S2": (-2.0, -1.5),
    "SA_S3": ( 0.0, -1.5),
    "SA_S4": ( 2.0, -1.5),
    "SA_S5": ( 4.0, -1.5),
    # Charging station approach points
    "N_CS1": (-8.5,  0.0),
    "N_CS2": ( 8.5,  0.0),
    # Dock nodes let A* finish at the exact robot stop point.
    "DOCK_WS1": (-6.0,  3.5),
    "DOCK_WS2": ( 0.0,  3.5),
    "DOCK_WS3": ( 6.0,  3.5),
    "DOCK_WS4": (-6.0, -3.5),
    "DOCK_WS5": ( 0.0, -3.5),
    "DOCK_WS6": ( 6.0, -3.5),
    # S docks are at y=±1.5 next to the storage-aisle nodes; same y, ±1m east.
    "DOCK_S1": (-3.0,  1.5),
    "DOCK_S2": (-1.0,  1.5),
    "DOCK_S3": ( 1.0,  1.5),
    "DOCK_S4": ( 3.0,  1.5),
    "DOCK_S5": (-3.0, -1.5),
    "DOCK_S6": (-1.0, -1.5),
    "DOCK_S7": ( 1.0, -1.5),
    "DOCK_S8": ( 3.0, -1.5),
}

# Bidirectional edges verified against the physical obstacles.
GRAPH_EDGES = [
    ("N1", "N2"), ("N2", "N3"), ("N3", "N4"), ("N4", "N5"),
    ("N11", "N12"), ("N12", "N13"), ("N13", "N14"), ("N14", "N15"),
    ("N1", "N6"),   ("N6", "N11"),
    ("N5", "N10"),  ("N10", "N15"),
    ("N2", "SA_N1"), ("SA_N1", "SA_S1"), ("SA_S1", "N12"),
    ("N3", "SA_N3"), ("SA_N3", "SA_S3"), ("SA_S3", "N13"),
    ("N4", "SA_N5"), ("SA_N5", "SA_S5"), ("SA_S5", "N14"),
    # North aisle (y=+1.5) — let robots traverse east-west between shelves
    ("SA_N1", "SA_N2"), ("SA_N2", "SA_N3"),
    ("SA_N3", "SA_N4"), ("SA_N4", "SA_N5"),
    # South aisle (y=-1.5)
    ("SA_S1", "SA_S2"), ("SA_S2", "SA_S3"),
    ("SA_S3", "SA_S4"), ("SA_S4", "SA_S5"),
    ("N_CS1", "N6"),
    ("N_CS2", "N10"),
    # Workstation docks connect to the nearest outer corridor.
    ("N1",  "DOCK_WS1"),  # (-7,3) → (-6,3.5)
    ("N3",  "DOCK_WS2"),  # ( 0,3) → ( 0,3.5)
    ("N5",  "DOCK_WS3"),  # ( 7,3) → ( 6,3.5)
    ("N11", "DOCK_WS4"),  # (-7,-3) → (-6,-3.5)
    ("N13", "DOCK_WS5"),  # ( 0,-3) → ( 0,-3.5)
    ("N15", "DOCK_WS6"),  # ( 7,-3) → ( 6,-3.5)
    # Storage docks connect horizontally to their aisle node.
    ("SA_N1", "DOCK_S1"),  # (-4,1.5) → (-3,1.5)
    ("SA_N2", "DOCK_S2"),  # (-2,1.5) → (-1,1.5)
    ("SA_N3", "DOCK_S3"),  # ( 0,1.5) → ( 1,1.5)
    ("SA_N4", "DOCK_S4"),  # ( 2,1.5) → ( 3,1.5)
    ("SA_S1", "DOCK_S5"),  # (-4,-1.5) → (-3,-1.5)
    ("SA_S2", "DOCK_S6"),  # (-2,-1.5) → (-1,-1.5)
    ("SA_S3", "DOCK_S7"),  # ( 0,-1.5) → ( 1,-1.5)
    ("SA_S4", "DOCK_S8"),  # ( 2,-1.5) → ( 3,-1.5)
]

# Obstacle half-extents include the robot radius.
ROBOT_RADIUS = 0.18  # metres (bounding radius for collision)
OBSTACLE_BOXES = [
    # 4 shelves at y=0, x ∈ {-3, -1, +1, +3} — size 1.0 × 2.0 m
    {"name": "shelf_1", "cx": -3.0, "cy": 0.0,
     "hx": 0.5 + ROBOT_RADIUS, "hy": 1.0 + ROBOT_RADIUS},
    {"name": "shelf_2", "cx": -1.0, "cy": 0.0,
     "hx": 0.5 + ROBOT_RADIUS, "hy": 1.0 + ROBOT_RADIUS},
    {"name": "shelf_3", "cx":  1.0, "cy": 0.0,
     "hx": 0.5 + ROBOT_RADIUS, "hy": 1.0 + ROBOT_RADIUS},
    {"name": "shelf_4", "cx":  3.0, "cy": 0.0,
     "hx": 0.5 + ROBOT_RADIUS, "hy": 1.0 + ROBOT_RADIUS},
    # Workstation tables (Line A at y=+5, Line B at y=-5)
    # Each table: 2.0 × 1.5 m centered at (x, ±5) for x ∈ {-6, 0, +6}
    {"name": "WS1_table", "cx": -6.0, "cy":  5.0,
     "hx": 1.0 + ROBOT_RADIUS, "hy": 0.75 + ROBOT_RADIUS},
    {"name": "WS2_table", "cx":  0.0, "cy":  5.0,
     "hx": 1.0 + ROBOT_RADIUS, "hy": 0.75 + ROBOT_RADIUS},
    {"name": "WS3_table", "cx":  6.0, "cy":  5.0,
     "hx": 1.0 + ROBOT_RADIUS, "hy": 0.75 + ROBOT_RADIUS},
    {"name": "WS4_table", "cx": -6.0, "cy": -5.0,
     "hx": 1.0 + ROBOT_RADIUS, "hy": 0.75 + ROBOT_RADIUS},
    {"name": "WS5_table", "cx":  0.0, "cy": -5.0,
     "hx": 1.0 + ROBOT_RADIUS, "hy": 0.75 + ROBOT_RADIUS},
    {"name": "WS6_table", "cx":  6.0, "cy": -5.0,
     "hx": 1.0 + ROBOT_RADIUS, "hy": 0.75 + ROBOT_RADIUS},
]


# Occupancy-grid inflation already closes the gaps between shelves.
SHELF_GAP_BOXES = [
]

# Shared keep-out list for line checks and occupancy-grid planning.
PLANNER_KEEP_OUT_BOXES = OBSTACLE_BOXES + SHELF_GAP_BOXES


def get_inactive_robot_obstacles(num_active_robots: int):
    """Generate obstacle boxes for INACTIVE robots (physically present in
    Webots but not participating in the current scenario).
    
    In Scenario A (3 robots), robots 4-8 sit at their parking spots as
    physical obstacles. The planner must route around them.
    
    Returns list of (cx, cy, half_w, half_h) boxes for inactive robots.
    """
    inactive_obstacles = []
    robot_obstacle_radius = 0.25  # slightly larger than physical robot (0.18m)
    for rid, pos in PARKING_SPOTS.items():
        if rid > num_active_robots:
            # This robot is inactive — add as obstacle
            inactive_obstacles.append(
                (pos[0], pos[1], robot_obstacle_radius, robot_obstacle_radius)
            )
    return inactive_obstacles


def get_full_keepout_boxes(num_active_robots: int):
    """Get complete list of keep-out boxes including inactive robots.
    Use this instead of PLANNER_KEEP_OUT_BOXES when scenario is known."""
    return PLANNER_KEEP_OUT_BOXES + get_inactive_robot_obstacles(num_active_robots)


def line_intersects_obstacles(p1, p2, boxes=None):
    """Liang-Barsky line-AABB intersection: True if segment p1→p2
    intersects ANY box in `boxes`. Defaults to PLANNER_KEEP_OUT_BOXES
    (i.e. physical obstacles + shelf-gap keep-outs) so callers get
    "is this segment OK to plan?" semantics.

    Pass `OBSTACLE_BOXES` explicitly if you only want physical-
    collision semantics (e.g. for verify_layout).
    """
    if boxes is None:
        boxes = PLANNER_KEEP_OUT_BOXES
    x1, y1 = p1
    x2, y2 = p2
    dx = x2 - x1
    dy = y2 - y1
    for box in boxes:
        cx, cy = box['cx'], box['cy']
        hx, hy = box['hx'], box['hy']
        t_min = 0.0
        t_max = 1.0
        clipped_out = False
        for p, q in [(-dx, x1 - (cx - hx)),
                     ( dx, (cx + hx) - x1),
                     (-dy, y1 - (cy - hy)),
                     ( dy, (cy + hy) - y1)]:
            if abs(p) < 1e-9:
                if q < 0:
                    clipped_out = True
                    break
            else:
                t = q / p
                if p < 0:
                    if t > t_max:
                        clipped_out = True
                        break
                    if t > t_min:
                        t_min = t
                else:
                    if t < t_min:
                        clipped_out = True
                        break
                    if t < t_max:
                        t_max = t
        if not clipped_out:
            return True   # this box is intersected
    return False  # no box hit


# Each task location maps to a graph node with a clear final approach.
LOCATION_TO_NODE = {
    "WS1": "DOCK_WS1",  "WS2": "DOCK_WS2",  "WS3": "DOCK_WS3",
    "WS4": "DOCK_WS4",  "WS5": "DOCK_WS5",  "WS6": "DOCK_WS6",
    "S1": "DOCK_S1",    "S2": "DOCK_S2",    "S3": "DOCK_S3",
    "S4": "DOCK_S4",
    "S5": "DOCK_S5",    "S6": "DOCK_S6",    "S7": "DOCK_S7",
    "S8": "DOCK_S8",
    # Charging stations
    "CS1": "N_CS1",
    "CS2": "N_CS2",
}

# ROBOT PARAMETERS
MAX_ROBOTS = 8
# (ROBOT_RADIUS is defined above near OBSTACLE_BOXES; same value 0.18m)
WHEEL_RADIUS = 0.033         # metres
WHEEL_BASE = 0.287           # metres (distance between wheels)
MAX_LINEAR_SPEED = 0.26      # m/s (TurtleBot3 Waffle max)
MAX_ANGULAR_SPEED = 1.82     # rad/s
GOAL_TOLERANCE = 0.3         # metres - distance to consider goal reached
HEADING_TOLERANCE = 0.15     # radians - heading tolerance for rotation

BATTERY_CAPACITY = 100.0     # percentage
BATTERY_DEPLETION_TIME_SECONDS = 1800.0
BATTERY_DRAIN_RATE = BATTERY_CAPACITY / BATTERY_DEPLETION_TIME_SECONDS
BATTERY_CHARGE_RATE = BATTERY_DRAIN_RATE * 15.0
INITIAL_BATTERY_MIN = 25.0
INITIAL_BATTERY_MAX = BATTERY_CAPACITY
LOW_BATTERY_THRESHOLD = 25.0   # % - trigger RETURN to charging station
TASK_ABORT_BATTERY_THRESHOLD = 15.0  # % - abort an active task immediately
MIN_TASK_BATTERY     = LOW_BATTERY_THRESHOLD  # % - minimum charge for dispatch
                              # Must be lower than LOW_BATTERY_THRESHOLD so a
                              # robot returning to charge isn't immediately
                              # ineligible — it's allowed to finish its trip.
FULL_BATTERY_THRESHOLD = 95.0 # % - leave charging station once we hit this
ASSIGNMENT_FAILURE_TTL = 5.0  # seconds before retrying a failed robot/task pair

# Deadlock recovery.  An active robot that moves less than the progress
# distance for this long is considered physically stuck.  Nearby stuck
# robots are relocated as one group so their new positions are checked
# against each other before any Webots node is moved.
STALL_RELOCATION_TIMEOUT = 6.0  # reserve physical escape for sustained stalls
JOINT_STALL_RELOCATION_TIMEOUT = 8.0  # joint-mode route-proximate recovery deadline
JOINT_STALL_RECOVERY_COOLDOWN = 2.0   # retry interval when recovery routing fails
STALL_PROGRESS_DISTANCE = 0.10   # normal turning/slowdown still counts as progress
MIN_NAV_DISPLACEMENT = 0.15  # metres - reject routes that do not move the robot
STALL_GROUP_DISTANCE = 1.8       # metres joining stuck robots into one group
RELOCATION_PEER_CLEARANCE = 0.85  # minimum landing-point centre separation

# Planning runs inside Webots' synchronous controller step. These limits
# prevent a dense search from freezing simulation time.
SPACE_TIME_DETOUR_BUDGET_SECONDS = 0.05
SPACE_TIME_DETOUR_MAX_EXPANSIONS = 5000
PROACTIVE_SCAN_BUDGET_SECONDS = 0.10
PROACTIVE_SCAN_MAX_REPLANS = 1

class RobotState:
    """
    Robot lifecycle states.

    State transitions:
        IDLE → EN_ROUTE_PICKUP → CARRYING → EN_ROUTE_DELIVERY
              ↓                                      ↓
        RETURNING_TO_CHARGE                  RETURNING_HOME
              ↓                                      ↓
        CHARGING ────────────────────────────────→ IDLE

    All states are exposed as one-hot bits to the PPO scheduler
    (eight-state encoding at indices 3..10).
    """
    IDLE = "idle"
    EN_ROUTE_PICKUP = "en_route_pickup"
    CARRYING = "carrying"
    EN_ROUTE_DELIVERY = "en_route_delivery"
    RETURNING_HOME = "returning_home"           # delivery done → home spot
    RETURNING_TO_CHARGE = "returning_to_charge" # low battery → CS, not charging yet
    CHARGING = "charging"                       # AT the CS, battery refilling

    # Reserved for model compatibility and future coordinator use.
    WAITING = "waiting"

# TASK PARAMETERS
class TaskStatus:
    PENDING = "pending"
    ASSIGNED = "assigned"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


PRIORITY_COMPLETION_TIME_RANGES = {
    2: (400, 450),
    3: (250, 300),
}


def validate_priority_max_completion_seconds(priority, value):
    """Validate one priority deadline and return its canonical value."""
    if isinstance(priority, bool):
        raise ValueError("task priority must be 1, 2, or 3")
    try:
        numeric_priority = float(priority)
    except (TypeError, ValueError) as exc:
        raise ValueError("task priority must be 1, 2, or 3") from exc
    if not math.isfinite(numeric_priority) or not numeric_priority.is_integer():
        raise ValueError("task priority must be 1, 2, or 3")
    canonical_priority = int(numeric_priority)
    if canonical_priority not in (1, 2, 3):
        raise ValueError("task priority must be 1, 2, or 3")
    if canonical_priority == 1:
        if value is not None:
            raise ValueError("priority 1 must not have a completion deadline")
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"priority {canonical_priority} completion deadline must be an integer")
    lower, upper = PRIORITY_COMPLETION_TIME_RANGES[canonical_priority]
    if not lower <= value <= upper:
        raise ValueError(
            f"priority {canonical_priority} completion deadline must be "
            f"between {lower} and {upper} seconds")
    return value


def _priority_deadline_from_env(priority, default):
    name = f"SMART_FACTORY_PRIORITY_{priority}_MAX_COMPLETION_SECONDS"
    raw = os.environ.get(name)
    if raw is None:
        value = default
    else:
        try:
            value = int(raw.strip(), 10)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be an integer") from exc
    return validate_priority_max_completion_seconds(priority, value)


# Versioned task-level SLA configuration. These values define task metadata;
# training reward/scoring integration is deliberately handled separately.
PRIORITY_MAX_COMPLETION_SECONDS = {
    1: None,
    2: _priority_deadline_from_env(2, 425),
    3: _priority_deadline_from_env(3, 275),
}

# EXPERIMENTAL SCENARIOS
SCENARIOS = {
    "A": {
        "name": "Small Fleet",
        "num_robots": 3,
        "task_interval": 30.0,  # seconds between task arrivals (Poisson mean)
        "initial_task_immediately": True,
        "description": "3 robots, low task arrival rate (1 task per 30 seconds)"
    },
    "B": {
        "name": "Medium Fleet",
        "num_robots": 5,
        "task_interval": 15.0,
        "initial_task_immediately": True,
        "description": "5 robots, moderate task arrival rate (1 task per 15 seconds)"
    },
    "C": {
        "name": "Large Fleet",
        "num_robots": 8,
        "task_interval": 8.0,
        "initial_task_immediately": True,
        "description": "8 robots, high task arrival rate (1 task per 8 seconds)"
    },
}

# Startup is event-driven: the timeout is only a failure guard, never a
# substitute for the per-robot READY handshake.
STARTUP_CONFIG = {
    "wait_for_all_robots": True,
    "robot_ready_timeout_seconds": 30.0,
    "minimum_stabilization_steps": 1,
    "dispatch_immediately_when_ready": True,
    "dispatch_when_no_tasks": False,
    "allow_partial_robot_startup": False,
}

# RL TRAINING PARAMETERS (PPO)
RL_ENVIRONMENT_VERSION = (
    "rl-scheduling-v32-headless-watchdog-timer-parity")

RL_CONFIG = {
    "learning_rate": 3e-4,
    "gamma": 0.99,            # discount factor
    "gae_lambda": 0.95,       # GAE lambda
    "clip_epsilon": 0.2,      # PPO clipping
    "entropy_coeff": 0.01,    # entropy bonus
    "value_coeff": 0.5,       # value loss coefficient
    "max_grad_norm": 0.5,     # gradient clipping
    "num_epochs": 4,          # PPO epochs per update
    "batch_size": 64,
    "buffer_size": 2048,
    "hidden_size": 256,
    "num_layers": 2,
    "training_episodes": 5000,
    "eval_interval": 100,
    "save_interval": 500,
}

# Versioned DQN/SARSA scheduler defaults.  These models are opt-in and are
# never used without a compatible checkpoint.
RL_SCHEDULING_CONFIG = {
    "environment": {
        "version": RL_ENVIRONMENT_VERSION,
        "max_robots": MAX_ROBOTS,
        "max_tasks": 20,
        "max_steps_per_episode": 64,
        "no_op_enabled": True,
    },
    "reward": {
        "task_completion": 10.0,
        "valid_assignment": 0.5,
        "priority": 0.5,
        "invalid_action": -5.0,
        "no_op": -2.0,
        "collision": -100.0,
        # A deadlock is handled by runtime recovery and is not itself a
        # safety violation. Penalise only an actual collision.
        "deadlock": 0.0,
        "age_bonus": 0.5,
        "waiting_weight": -0.03,
        "distance_weight": -0.08,
    },
    "dqn": {
        "backend": "numpy-cpu",
        "learning_rate": 1e-4,
        "gamma": 0.99,
        "batch_size": 128,
        "replay_capacity": 100000,
        "warmup_steps": 5000,
        "target_update_interval": 500,
        "epsilon_start": 1.0,
        "epsilon_end": 0.02,
        "epsilon_decay_steps": 50000,
        "double_dqn": True,
    },
    "sarsa": {
        "learning_rate": 0.05,
        "gamma": 0.99,
        "epsilon_start": 1.0,
        "epsilon_end": 0.02,
        "epsilon_decay": 0.999,
    },
}

# State space dimensions for RL
# Per robot: x, y, heading, state(one-hot 8), battery, has_task = 13
# + pending tasks: num_pending, avg_distance_to_tasks
# + congestion map: grid_cells
GRID_RESOLUTION = 1.0  # metres per grid cell for congestion map
GRID_WIDTH = 20        # cells
GRID_HEIGHT = 16       # cells

# Reward function weights
REWARD_TASK_COMPLETE = 10.0
REWARD_IDLE_PENALTY = -0.01   # per timestep per idle robot
REWARD_CONGESTION_PENALTY = -0.5
REWARD_DISTANCE_PENALTY = -0.1  # per metre of empty travel
REWARD_BALANCE_BONUS = 1.0    # for balanced workload distribution
REWARD_TASK_FAILURE = -10.0   # assigned task aborted after policy commitment

# LOGGING & METRICS
LOG_INTERVAL = 250  # timesteps between log outputs
METRICS_FILE_PREFIX = "experiment_results"


# Disabled because the shelf-gap clearance is too narrow for reliable DWA.
CROSSING_WAYPOINTS = {}  # Disabled: shelf gaps too narrow (0.32m clearance) for reliable DWA
