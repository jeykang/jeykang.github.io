"""Draws the site's artwork from the road network of CARLA's Town04.

Every road below follows the route waypoints in HPC-CARLA
(leaderboard/data/training_routes/routes_town04_*.xml), rounded to one metre
and listed in the direction of travel. A few points were added where roads
join. x points east, y south, z up.

The drawing is a plan oblique: the map is turned by 45 degrees and height is
drawn straight up, so nothing on the ground is distorted.
"""

import json
import math
import random

TURN = math.cos(math.pi / 4)
LIFT = 2.6          # screen units per metre of height
CENTRE = (1, 22)    # the middle of the interchange

HIGHWAY, RAMP, STREET = 15, 8.5, 8.5
SLAB = 4            # how thick the roads are drawn


def _points(text):
    """'x,y x,y,z ...' as a list of (x, y, z)."""
    out = []
    for item in text.split():
        xyz = [float(v) for v in item.split(",")]
        out.append((xyz[0], xyz[1], xyz[2] if len(xyz) > 2 else 0.0))
    return out


GROUND = {
    "southbound": (HIGHWAY, _points(
        "221,-396 194,-396 159,-396 137,-395 104,-387 79,-377 44,-353 24,-333 2,-299 -16,-239 "
        "-17,-200 -17,-161 -16,-110 -16,-40 -16,46 -15,141 -16,235 -20,264 -53,333 -66,348 -142,395")),
    "northbound": (HIGHWAY, _points(
        "-58,384 -33,358 11,271 17,220 16,162 16,60 15,-47 15,-99 15,-132 11,-181 11,-221 39,-300 84,-344 "
        "124,-360 153,-365 188,-364 261,-364 287,-359 314,-348 343,-327 365,-299 376,-275 382,-240 "
        "386,-213 386,-183 382,-147 385,-115 384,-34 362,5 331,10,1 308,10,1 281,9.5,2.5")),
    "west": (HIGHWAY, _points(
        "-331,6 -402,6 -439,7 -481,27 -503,53 -514,101 -514,132 -515,201 -515,242 -507,297 -488,340 "
        "-476,359 -448,388 -420,408 -391,423 -353,433 -321,436 -277,436 -227,436 -177,435 -146,429 "
        "-113,418 -84,403 -58,384 -33,358")),
    "northwest": (HIGHWAY, _points(
        "44,-353 28,-338 8,-311 -28,-247 -39,-232 -98,-168 -140,-133 -198,-103 -235,-91 -279,-84 "
        "-310,-83 -352,-64 -380,-17 -385,-6 -402,6 -439,7")),
    "southeast": (HIGHWAY, _points(
        "-58,384 -29,354 27,297 55,270 82,249 134,221 220,192 321,147 382,93 399,53 410,-12 413,-80")),
    "east": (HIGHWAY, _points(
        "288,41,2 347,42 412,-33 413,-80 413,-148 414,-241 409,-273 395,-310 362,-352 322,-379 271,-395 221,-396")),
    "link": (HIGHWAY, _points("-380,-17 -381,0 -357,30 -306,34,1 -256,34,2.5")),
    "main": (STREET, _points("13,-171 53,-171 113,-171 188,-171 244,-171 301,-171 357,-171 384,-171")),
    "ring": (STREET, _points(
        "381,-81 349,-67 333,-68 315,-78 314,-104 311,-130 311,-182 312,-260 303,-296 287,-308 266,-310 "
        "215,-310 160,-310 128,-305 96,-284 77,-264 64,-235 59,-203 59,-189 72,-171")),
    "inner": (STREET, _points(
        "311,-130 326,-118 337,-118 351,-131 352,-158 352,-180 352,-235 340,-249 303,-249 245,-248 "
        "200,-247 182,-244 152,-230 137,-212 131,-186 117,-171")),
    "cross_1": (STREET, _points(
        "203,-364 202,-326 201,-260 200,-237 199,-183 198,-161 215,-126 231,-120 246,-120 272,-120 "
        "300,-120 311,-130")),
    "cross_2": (STREET, _points("259,-310 259,-259 259,-236 258,-182 258,-158 258,-132 246,-120")),
}

# The four loop ramps. The slice is the part level with the raised highway.
RAMPS = {
    "loop_n": (slice(0, 4), _points(
        "-1,6,11 -63,6,10 -106,-10,9 -119,-36,8 -112,-72,6 -87,-94,3 -73,-98,2 -61,-99,1 -44,-94 -36,-89 "
        "-16,-47 -16,-10")),
    "loop_e": (slice(8, 13), _points(
        "15,0 15,-47 34,-90 67,-104 83,-104,1 97,-100,2 118,-86,4 132,-58,7 132,-48,8 128,-28,10 "
        "119,-13,10 25,6,11 -1,6,11")),
    "loop_s": (slice(0, 5), _points(
        "-2,38,11 16,38,11 112,51,10 121,61,10 129,86,8 127,106,7 114,128,4 97,140,2 77,145,1 66,146,1 "
        "42,138 34,132 16,60 16,20")),
    "loop_w": (slice(12, 16), _points(
        "-16,10 -16,52 -26,125 -35,133 -42,139 -54,144 -63,145 -87,143,1 -106,133,2 -119,117,4 -125,95,6 "
        "-125,80,7 -118,64,8 -107,50,9 -68,37,10 -2,38,11")),
}

# The highway that crosses over the interchange. It starts and stops on
# straight stretches of the ground roads it joins, which hides the joints.
RAISED = {
    "westbound": (HIGHWAY, _points(
        "320,10,1 308,10,1 255,9,4 183,8,8 123,7,10 49,6,11 -1,6,11 -63,6,10 -114,6,9 -179,6,6 -264,6,2 "
        "-331,6 -361,6")),
    "eastbound": (HIGHWAY, _points(
        "-331,32 -306,34,1 -205,34,4 -127,37,9 -65,37,10 -2,38,11 54,38,11 171,39,9 288,41,2 318,41.5,1")),
}


# ------------------------------------------------------------- Projection

def project(point, height=None):
    x, y, z = point
    if height is not None:
        z = height
    return (x - y) * TURN, (x + y) * TURN - z * LIFT


def _path(points, dy=0.0, close=False):
    text = "".join(
        f"{'L' if i else 'M'}{x:.1f} {y + dy:.1f}" for i, (x, y) in enumerate(points))
    return text.replace(".0 ", " ").replace(".0L", "L") + ("Z" if close else "")


def _stroke(name, width, d):
    return f'<path class="{name}" stroke-width="{width:g}" d="{d}"/>'


# ------------------------------------------------------------ Road drawing

def _lines(roads):
    return [(w, [project(p) for p in pts]) for w, pts in roads]


def _trim(line, length=SLAB + 1):
    """A line with a little cut off both ends."""
    out = list(line)
    for end, inner in ((0, 1), (-1, -2)):
        (x, y), (ix, iy) = out[end], out[inner]
        t = length / math.dist((x, y), (ix, iy))
        out[end] = (x + (ix - x) * t, y + (iy - y) * t)
    return out


def _body(lines):
    """The outline of some roads and, below it, the side of the slab."""
    return "".join(
        [_stroke("side", w + 2, _path(p, SLAB)) for w, p in lines]
        + [_stroke("edge", w + 2, _path(p)) for w, p in lines])


def _surface(lines):
    """The road surface and lane marks. Drawn over every outline, so that
    roads run into each other where they meet."""
    return "".join(
        [_stroke("top", w, _path(p)) for w, p in lines]
        + [_stroke("lane", 1, _path(p)) for w, p in lines if w == HIGHWAY])


def _shadows():
    out = []
    for w, pts in [*RAISED.values(), *((RAMP, pts) for _, pts in RAMPS.values())]:
        cast = []
        for p in pts:
            x, y = project(p, 0)
            cast.append((x + p[2] * 2.2, y + p[2] * 1.1))
        out.append(_stroke("shade", w, _path(cast)))
    return f'<g class="shades">{"".join(out)}</g>'


def _piers():
    out = []
    for name in ("westbound", "eastbound"):
        pts = RAISED[name][1]
        for a, b in zip(pts, pts[1:]):
            count = max(1, round(math.dist(a[:2], b[:2]) / 32))
            for i in range(count):
                t = (i + 0.5) / count
                p = tuple(a[k] + (b[k] - a[k]) * t for k in range(3))
                if p[2] > 2.5:
                    x, y = project(p)
                    out.append(f"M{x:.1f} {y:.1f}V{project(p, 0)[1]:.1f}")
    return f'<path class="pier" d="{"".join(out)}"/>'


def _beside(points, distance):
    """A line running alongside a road, to the left of its direction."""
    out = []
    for i, p in enumerate(points):
        a, b = points[max(i - 1, 0)], points[min(i + 1, len(points) - 1)]
        length = math.dist(a[:2], b[:2])
        out.append((p[0] + (b[1] - a[1]) / length * distance, p[1] - (b[0] - a[0]) / length * distance, 0.0))
    return out


def _west_loop():
    """The ground inside the west loop."""
    edge = GROUND["west"][1] + _points("11,271 17,220 16,162 16,60 16,6 -63,6 -179,6 -331,6")
    return _path([project(p, 0) for p in edge], close=True)


def _unrecorded():
    """No route drives the inner carriageway of the west loop, so it is only
    outlined, one highway's width inside the outer one."""
    west = GROUND["west"][1][3:-3]
    lines = (_points("-357,22") + _beside(west, 25) + _points("-140,403"),
             _points("-357,38") + _beside(west, 40) + _points("-144,388"))
    return "".join(_path([project(p, 0) for p in line]) for line in lines)


def symbols():
    """The road drawing as reusable groups, coloured by CSS."""
    ground, raised = _lines(GROUND.values()), _lines(RAISED.values())
    ramps = _lines((RAMP, pts) for _, pts in RAMPS.values())
    level = _lines((RAMP, pts[part]) for part, pts in RAMPS.values())
    return (
        f'<g id="town-ground">{_shadows()}<path class="plan" d="{_unrecorded()}"/>'
        f'{_body(ground)}{_body(ramps)}{_surface(ground + ramps)}</g>'
        # Outlines stop short of the surface here, or they would show at the joints.
        f'<g id="town-raised">{_piers()}{_body([(w, _trim(p)) for w, p in raised])}{_surface(level + raised)}</g>'
        f'<path id="town-west" d="{_west_loop()}"/>'
    )


# -------------------------------------------------------------------- Cars
# Closed circuits through the network, in the direction of travel.

def _leg(road, start, stop):
    """A stretch of road as (point, raised) pairs, from the waypoint nearest
    to start to the one nearest to stop."""
    if road in RAMPS:
        part, pts = RAMPS[road]
        # A car changes level one waypoint before the surfaces join.
        raised = range(part.start - 1, part.stop + 1)
    else:
        pts = (RAISED if road in RAISED else GROUND)[road][1]
        raised = range(len(pts)) if road in RAISED else ()

    def nearest(target):
        return min(range(len(pts)), key=lambda i: math.dist(pts[i][:2], target))

    a, b = nearest(start), nearest(stop)
    order = range(a, b + 1) if b >= a else range(a, b - 1, -1)
    return [(pts[i], i in raised) for i in order]


def circuits():
    """(metres per second, number of cars, legs) for each circuit."""
    loop_n = _leg("loop_n", (-63, 6), (-16, -10))
    loop_e = _leg("loop_e", (15, -47), (-1, 6))
    loop_s = _leg("loop_s", (16, 38), (16, 20))
    loop_w = _leg("loop_w", (-16, 52), (-2, 38))
    west = _leg("westbound", (-63, 6), (-361, 6)) + _leg("west", (-402, 6), (-58, 384))
    return [
        (13, 3, loop_n + loop_w + loop_s + loop_e),
        (22, 3, west + _leg("northbound", (-33, 358), (16, 60)) + loop_e),
        (24, 3, _leg("eastbound", (-306, 34), (288, 41)) + _leg("east", (347, 42), (221, -396))
         + _leg("southbound", (194, -396), (44, -353)) + _leg("northwest", (28, -338), (-352, -64))
         + _leg("link", (-380, -17), (-357, 30))),
        (24, 3, west + _leg("southeast", (-29, 354), (410, -12)) + _leg("east", (413, -80), (221, -396))
         + _leg("southbound", (194, -396), (-16, 46)) + loop_w + loop_s + loop_e),
        (18, 2, _leg("northbound", (15, -99), (331, 10)) + _leg("westbound", (308, 10), (-1, 6))
         + loop_n + loop_w + loop_s + _leg("northbound", (15, -47), (15, -47))),
        (9, 1, _leg("main", (301, -171), (113, -171)) + _leg("ring", (72, -171), (59, -203))
         + _leg("ring", (64, -235), (312, -260)) + _leg("ring", (311, -182), (311, -182))),
        (9, 1, _leg("main", (357, -171), (188, -171)) + _leg("inner", (117, -171), (352, -180))),
    ]


def _circuit_data():
    data = []
    for speed, count, legs in circuits():
        flat = []
        for point, raised in legs:
            x, y = project(point)
            item = [round(x, 1), round(y, 1), int(raised)]
            if not flat or flat[-1][:2] != item[:2]:
                flat.append(item)
        if flat[0][:2] == flat[-1][:2]:
            flat.pop()
        data.append({"speed": speed, "cars": count, "path": flat})
    return data


def circuit_json():
    return json.dumps(_circuit_data(), separators=(",", ":"))


CAR = "M-7.5-3.6H3.5L8 0 3.5 3.6H-7.5Z"


def cars():
    """Where each car starts: (x, y, heading, raised)."""
    out = []
    for number, circuit in enumerate(_circuit_data()):
        path = circuit["path"]
        ends = list(zip(path, path[1:] + path[:1]))
        total = sum(math.dist(a[:2], b[:2]) for a, b in ends)
        for i in range(circuit["cars"]):
            left = total * ((i + 0.37 * (number + 1)) / circuit["cars"] % 1)
            for a, b in ends:
                length = math.dist(a[:2], b[:2])
                if left <= length:
                    t = left / length
                    out.append((
                        a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t,
                        math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])), a[2]))
                    break
                left -= length
    return out


# ------------------------------------------------------------------- Stack
# The interchange on the top plate of a stack: three thin tiers of metadata
# over a block of files that runs off the bottom of the page.

PLATE = 158         # half the width of a plate, in metres
SHRINK = 0.82


def _clip(points):
    """The runs of a road that lie on a plate."""
    lo = [c - PLATE for c in CENTRE]
    hi = [c + PLATE for c in CENTRE]
    out = []
    for a, b in zip(points, points[1:]):
        t0, t1 = 0.0, 1.0
        for k in (0, 1):
            d = b[k] - a[k]
            if abs(d) < 1e-9:
                if not lo[k] <= a[k] <= hi[k]:
                    t0, t1 = 1.0, 0.0
                continue
            near, far = sorted(((lo[k] - a[k]) / d, (hi[k] - a[k]) / d))
            t0, t1 = max(t0, near), min(t1, far)
        if t0 < t1:
            start, stop = (tuple(a[k] + (b[k] - a[k]) * t for k in range(3)) for t in (t0, t1))
            if out and math.dist(out[-1][-1], start) < 1e-6:
                out[-1].append(stop)
            else:
                out.append([start, stop])
    return out


def stack(labels, gap=25, depth=420):
    """labels: the plates from top to bottom; the last is the block of files."""
    middle = project((*CENTRE, 0))
    half = PLATE * math.sqrt(2) * SHRINK
    out = []

    def shrink(point):
        return tuple(m + (v - m) * SHRINK for v, m in zip(point, middle))

    for i in reversed(range(len(labels))):
        block = i == len(labels) - 1
        x, y = middle[0], middle[1] + i * gap
        top, right, bottom, left = (x, y - half), (x + half, y), (x, y + half), (x - half, y)
        thick = depth if block else 4
        rim = [left, bottom, right]
        out.append(f'<path class="wall" d="{_path(rim + [(a, b + thick) for a, b in rim[::-1]], close=True)}"/>')
        if block:
            lines = "".join(
                f"M{a[0] + (b[0] - a[0]) * n / 14:.1f} {a[1] + (b[1] - a[1]) * n / 14:.1f}v{thick}"
                for a, b in ((left, bottom), (bottom, right)) for n in range(1, 14))
            lines += "".join(_path(rim, dy) for dy in range(13, depth, 13))
            out.append(f'<path class="grid" d="{lines}"/>')
        out.append(f'<path class="plate plate-{i}" d="{_path([top, right, bottom, left], close=True)}"/>')
        # Labels run along the lower right edge and end near the right corner.
        out.append(f'<text class="label" text-anchor="end" transform="translate({right[0]:.1f} {right[1]:.1f}) '
                   f'rotate(-45)" x="-9" y="-5.5">{labels[i]}</text>')

    roads = {HIGHWAY: "", RAMP: ""}
    names = [GROUND["southbound"], GROUND["northbound"], *RAISED.values(), *((RAMP, p) for _, p in RAMPS.values())]
    for width, pts in names:
        for run in _clip(pts):
            roads[width] += _path([shrink(project(p, 0)) for p in run])
    out += [_stroke("plate-road", round(w * SHRINK, 1), d) for w, d in roads.items()]
    return "".join(out)


# ------------------------------------------------------------------ Splats

def splats(shades, floor, box, count=1250, seed=4):
    """The interchange as flat ellipses, the way a splat renderer sees it.

    shades: colours for the roads and how common each one is.
    floor: colours for the ground.
    """
    rng = random.Random(seed)
    left, top, width, height = box
    scale = 3   # whole numbers at three times the size keep the file small

    def ellipse(x, y, rx, ry, turn):
        a = math.radians(turn)
        dx, dy = (round(2 * rx * scale * v) for v in (math.cos(a), math.sin(a)))
        shape = f"a{rx * scale:.0f} {max(ry * scale, 2):.0f} {turn:.0f} 1 0 "
        return f"M{x * scale - dx / 2:.0f} {y * scale - dy / 2:.0f}{shape}{dx} {dy}{shape}{-dx} {-dy}"

    layers = []
    ground = dict.fromkeys(floor, "")
    for _ in range(230):
        rx = rng.uniform(10, 30)
        ground[rng.choice(floor)] += ellipse(
            rng.uniform(left, left + width), rng.uniform(top, top + height), rx, rx * rng.uniform(.3, .7),
            rng.choice((45, -45)) + rng.gauss(0, 14))
    layers += ground.items()

    ramps = [(RAMP, pts) for _, pts in RAMPS.values()]
    for roads in [[*GROUND.values(), *ramps]] * 3 + [RAISED.values()] * 3:
        paint = dict.fromkeys(rng.sample(list(shades), len(shades)), "")
        for road, pts in roads:
            for a, b in zip(pts, pts[1:]):
                (ax, ay), (bx, by) = project(a), project(b)
                angle = math.atan2(by - ay, bx - ax)
                spots = math.dist((ax, ay), (bx, by)) * (road + 4) * count / 150000
                for _ in range(int(spots + rng.random())):
                    t, side = rng.random(), rng.gauss(0, .3) * road
                    x = ax + (bx - ax) * t - math.sin(angle) * side
                    y = ay + (by - ay) * t + math.cos(angle) * side
                    if not (left - 15 < x < left + width + 15 and top - 15 < y < top + height + 15):
                        continue
                    rx = min(15, 3 + rng.expovariate(1 / 3.6))
                    shade = rng.choices(list(shades), list(shades.values()))[0]
                    paint[shade] += ellipse(x, y, rx, rx * rng.uniform(.22, .5), math.degrees(angle) + rng.gauss(0, 11))
        layers += paint.items()
    body = "".join(f'<path fill="{shade}" d="{d}"/>' for shade, d in layers)
    view = " ".join(f"{v * scale:g}" for v in box)
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view}" width="{width}" height="{height}">{body}</svg>'


# -------------------------------------------------------------------- Mark

def mark():
    """The interchange reduced to a 100 x 100 sign: four loops and a crossing."""
    petal = [(0, -5), (-17, -22), (-17, -35), (-8, -44), (8, -44), (17, -35), (17, -22)]
    d = ""
    for turn in range(4):
        c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][turn]
        d += _path([(50 + x * c - y * s, 50 + x * s + y * c) for x, y in petal], close=True)
    return d
