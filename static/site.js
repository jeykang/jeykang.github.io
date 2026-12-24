// Drives the sixteen cars, and shows the buttons that need a script to work.

const print = document.querySelector("[data-print]");
if (print) {
  print.hidden = false;
  print.addEventListener("click", () => window.print());
}

const circuits = document.getElementById("circuits");
if (circuits) drive(JSON.parse(circuits.textContent));

function drive(data) {
  const cars = data.flatMap(({ speed, cars: count, path }, number) => {
    const marks = [0];
    path.forEach(([x, y], i) => {
      const [nx, ny] = path[(i + 1) % path.length];
      marks.push(marks[i] + Math.hypot(nx - x, ny - y));
    });
    const total = marks[path.length];
    return Array.from({ length: count }, (_, i) => ({
      path, marks, total, speed,
      at: total * (((i + 0.37 * (number + 1)) / count) % 1),
    }));
  });

  // The point a distance along a circuit: x, y and whether the road is raised.
  function locate({ path, marks, total }, distance) {
    const at = ((distance % total) + total) % total;
    let low = 0;
    let high = path.length - 1;
    while (low < high) {
      const middle = (low + high + 1) >> 1;
      if (marks[middle] <= at) low = middle;
      else high = middle - 1;
    }
    const [x, y, raised] = path[low];
    const [nx, ny] = path[(low + 1) % path.length];
    const t = (at - marks[low]) / (marks[low + 1] - marks[low]);
    return [x + (nx - x) * t, y + (ny - y) * t, raised];
  }

  const maps = [...document.querySelectorAll("[data-map]")].map((element) => {
    const layers = ["0", "1"].map((level) => element.querySelector(`[data-cars="${level}"]`));
    const nodes = [...element.querySelectorAll("[data-car]")].sort((a, b) => a.dataset.car - b.dataset.car);
    return { element, layers, nodes, visible: false };
  });

  function draw() {
    for (const map of maps) {
      if (!map.visible) continue;
      cars.forEach((car, i) => {
        const node = map.nodes[i];
        const [x, y, raised] = locate(car, car.at);
        const [ax, ay] = locate(car, car.at - 5);
        const [bx, by] = locate(car, car.at + 5);
        const heading = ((Math.atan2(by - ay, bx - ax) * 180) / Math.PI).toFixed(1);
        if (node.parentNode !== map.layers[raised]) map.layers[raised].append(node);
        node.setAttribute("transform", `translate(${x.toFixed(2)} ${y.toFixed(2)})`);
        node.firstElementChild.setAttribute("transform", `translate(0 2.6) rotate(${heading})`);
        node.lastElementChild.setAttribute("transform", `rotate(${heading})`);
      });
    }
  }

  const button = document.querySelector("[data-pause]");
  let running = !matchMedia("(prefers-reduced-motion: reduce)").matches;
  let last = 0;
  let frame = 0;

  function step(now) {
    const seconds = Math.min((now - last) / 1000, 0.1);
    last = now;
    for (const car of cars) car.at = (car.at + car.speed * seconds) % car.total;
    draw();
    frame = requestAnimationFrame(step);
  }

  function update() {
    cancelAnimationFrame(frame);
    if (running && maps.some((map) => map.visible)) {
      last = performance.now();
      frame = requestAnimationFrame(step);
    }
    button.textContent = running ? "Pause" : "Play";
  }

  const watcher = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      maps.find((map) => map.element === entry.target).visible = entry.isIntersecting;
    }
    draw();
    update();
  });
  for (const map of maps) watcher.observe(map.element);

  button.hidden = false;
  button.addEventListener("click", () => {
    running = !running;
    update();
  });
  update();
}
