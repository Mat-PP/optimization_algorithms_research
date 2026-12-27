import math
import re
from pathlib import Path

from cvrp import Instance


def read_instance(path):
    """Read an EUC_2D instance with fixed routes for Set A or free routes for Set X."""
    headers, sections = {}, {}
    section = None
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line == "EOF":
            break
        if line.endswith("_SECTION"):
            section = sections.setdefault(line, [])
        elif section is None:
            key, value = line.split(":", 1)
            headers[key.strip()] = value.strip()
        else:
            section.append(tuple(map(int, line.split())))

    if headers["TYPE"] != "CVRP" or headers["EDGE_WEIGHT_TYPE"] != "EUC_2D":
        raise ValueError("Expected a CVRP instance with EUC_2D distances")

    name = headers["NAME"]
    if not name.startswith(("A-", "X-")):
        raise ValueError("Expected a Set A or Set X instance")
    route_count = None
    if name.startswith("A-"):
        fleet = re.search(r"-k([0-9]+)$", name)
        if fleet is None:
            raise ValueError("The instance name must specify the fleet size")
        route_count = int(fleet[1])
    depot, end = sections["DEPOT_SECTION"]
    if end != (-1,):
        raise ValueError("Expected exactly one depot")

    coords = {i: (x, y) for i, x, y in sections["NODE_COORD_SECTION"]}
    demands = dict(sections["DEMAND_SECTION"])
    dimension = int(headers["DIMENSION"])
    if len(coords) != dimension or coords.keys() != demands.keys():
        raise ValueError("Inconsistent coordinates or demands")
    nodes = [depot[0], *sorted(coords.keys() - {depot[0]})]
    distances = tuple(
        tuple(math.floor(math.dist(coords[i], coords[j]) + 0.5) for j in nodes)
        for i in nodes
    )
    return Instance(name, tuple(demands[i] for i in nodes), distances,
                    int(headers["CAPACITY"]), route_count)


def read_solution(path):
    """Read routes and cost with customers numbered from 1, excluding the depot."""
    routes = []
    cost = None
    for line in Path(path).read_text().splitlines():
        if line.startswith("Route #"):
            routes.append(list(map(int, line.split(":", 1)[1].split())))
        elif line.startswith("Cost "):
            cost = int(line.split()[1])
    if cost is None:
        raise ValueError(f"Missing solution cost in {path}")
    return routes, cost


def write_solution(path, routes, cost):
    """Write a complete CVRPLIB solution before publishing its final path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"Route #{number}: {' '.join(map(str, route))}"
        for number, route in enumerate(routes, start=1)
    ]
    lines.append(f"Cost {cost}")
    temporary = path.with_suffix(".sol.tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(path)
