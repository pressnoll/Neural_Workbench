import * as T from "three";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";
export function mountScanner(canvas, dark) {
  const pi = Math.PI,
    tau = 2 * pi,
    V = T.Vector3,
    C = T.Color,
    clamp = T.MathUtils.clamp;
  let gl = new T.WebGLRenderer({ canvas, alpha: true, antialias: true }),
    scene = new T.Scene(),
    cam = new T.OrthographicCamera(-8, 8, 5, -5, 0.1, 100);
  const context = gl.getContext(),
    debug = context.getExtension("WEBGL_debug_renderer_info");
  const low =
    debug &&
    /swiftshader|llvmpipe|software/i.test(
      context.getParameter(debug.UNMASKED_RENDERER_WEBGL),
    );
  let seed = 103,
    random = () =>
      (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
  const add = (o) => {
    scene.add(o);
    return o;
  };

  add(new T.HemisphereLight(0xf5faff, 0x7670ff, 1.6));
  function light(x, y, z, col, power) {
    add(new T.DirectionalLight(col, power)).position.set(x, y, z);
  }
  light(-5, 9, 4, 0xffffff, 2.35);
  light(2, 5, -6, 0x76eaff, 3);
  light(-4, 1, -4, 0xb6c8ff, 1);
  function texture() {
    let a = document.createElement("canvas");
    a.width = a.height = 128;
    let ctx = a.getContext("2d"),
      g = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
    for (let [i, v] of [
      [0, 1],
      [0.16, 0.72],
      [0.46, 0.23],
      [1, 0],
    ])
      g.addColorStop(i, "rgba(255,255,255," + v + ")");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 128, 128);
    return new T.CanvasTexture(a);
  }
  const blur = texture();
  function glow(color, size, opacity = 1) {
    const o = add(
      new T.Sprite(
        new T.SpriteMaterial({
          map: blur,
          color,
          transparent: true,
          opacity,
          depthWrite: false,
          depthTest: false,
        }),
      ),
    );
    o.scale.setScalar(size);
    o.renderOrder = 10;
    return o;
  }
  const shadow = (x, w, col) => {
    const o = add(
      new T.Mesh(
        new T.PlaneGeometry(w, 5),
        new T.MeshBasicMaterial({
          color: col,
          map: blur,
          transparent: true,
          depthWrite: false,
          side: T.DoubleSide,
        }),
      ),
    );
    o.rotation.x = -pi / 2;
    o.position.set(x, -2.12, 0);
    o.renderOrder = -2;
    return o;
  };
  const mat = new T.MeshPhongMaterial({
    specular: 0x999bce,
    shininess: 42,
    transparent: true,
    side: T.FrontSide,
  });
  const ball = new T.SphereGeometry(1, low ? 10 : 16, low ? 8 : 12),
    box = low ? new T.BoxGeometry() : new RoundedBoxGeometry(1, 1, 1, 1, 0.085);
  const xs = [-6.3, -4.9, -3.35, -1.68, 0, 1.65, 3.2, 4.75, 6.2],
    colors = [
      "#354dea",
      "#5d47e4",
      "#3545da",
      "#7036c8",
      "#087be0",
      "#3557ee",
      "#079bb5",
      "#5d42e2",
      "#ed8b19",
    ];
  const levels = [],
    gold = new C(0xff720b),
    cyan = new C(0x27fff2),
    ice = new C(0x95afd0),
    violet = new C(0x4277ba);
  function lines(arr, color, opacity) {
    const geo = new T.BufferGeometry();
    geo.setAttribute("position", new T.Float32BufferAttribute(arr, 3));
    let m = new T.LineBasicMaterial({
      color,
      transparent: true,
      opacity,
      depthWrite: false,
    });
    return add(new T.LineSegments(geo, m));
  }
  function station(k, kind, n, depth, spacing) {
    const x = xs[k],
      dots = [],
      edges = [],
      base = new C(colors[k]),
      isNode = kind === "node";
    let m = mat.clone(),
      o = add(new T.InstancedMesh(isNode ? ball : box, m, n * n * depth)),
      temp = new T.Object3D();
    o.position.x = x;
    let cols = isNode ? (k === 8 ? 1 : 3) : n;
    for (let i = 0; i < n; i++)
      for (let j = 0; j < cols; j++)
        for (let a = 0; a < depth; a++) {
          let y = (i - (n - 1) / 2) * spacing,
            z = (j - (cols - 1) / 2) * (isNode ? 0.55 : spacing),
            u = (a - (depth - 1) / 2) * (kind === "sheet" ? 0.18 : spacing);
          let radius = k === 8 ? 0.18 : 0.102;
          temp.scale.set(
            ...(isNode
              ? [radius, radius, radius]
              : [
                  kind === "sheet" ? 0.125 : spacing * 0.94,
                  spacing * 0.94,
                  spacing * 0.94,
                ]),
          );
          temp.position.set(u, y, z);
          temp.updateMatrix();
          o.setMatrixAt(dots.length, temp.matrix);
          let tint = base
            .clone()
            .lerp(new C(k % 3 === 0 ? 0xb049ff : 0x13caff), random() * 0.47)
            .multiplyScalar(0.28 + random() * 0.68);
          if (k === 8) tint.copy(gold);
          dots.push({ pos: new V(u, y, z), tint, phase: random() });
          if (!isNode) {
            let [sx, sy, sz] = temp.scale.toArray().map((v) => v / 2);
            for (let b of [-1, 1])
              for (let c of [-1, 1])
                edges.push(
                  u - sx,
                  y + b * sy,
                  z + c * sz,
                  u + sx,
                  y + b * sy,
                  z + c * sz,
                  u + b * sx,
                  y - sy,
                  z + c * sz,
                  u + b * sx,
                  y + sy,
                  z + c * sz,
                  u + b * sx,
                  y + c * sy,
                  z - sz,
                  u + b * sx,
                  y + c * sy,
                  z + sz,
                );
          }
        }
    o.count = dots.length;
    const outline = lines(edges, 0x7691bd, 0.26);
    outline.position.x = x;
    levels.push({
      o,
      m,
      dots,
      outline,
      x,
      shadow: shadow(x, 3, 0x264898),
      base,
    });
  }
  station(0, "sheet", 10, 3, 0.31);
  station(1, "node", 8, 1, 0.4);
  station(2, "cube", 7, 3, 0.39);
  station(3, "node", 7, 1, 0.43);
  station(4, "cube", 6, 3, 0.4);
  station(5, "node", 7, 1, 0.39);
  station(6, "sheet", 5, 3, 0.39);
  station(7, "node", 8, 1, 0.33);
  station(8, "node", 4, 1, 0.59);
  const links = [];
  for (let k = 0; k < 8; k++) {
    let arr = [];
    for (let j = 0; j < 44; j++) {
      let a = levels[k].dots,
        b = levels[k + 1].dots;
      let p = a[Math.floor(random() * a.length)].pos.clone(),
        q = b[Math.floor(random() * b.length)].pos.clone();
      p.x += xs[k];
      q.x += xs[k + 1];
      let prev = p;
      for (let i = 1; i <= 10; i++) {
        let f = i / 10,
          r = p.clone().lerp(q, f * f * (3 - 2 * f));
        r.x = p.x + (q.x - p.x) * f;
        arr.push(...prev.toArray(), ...r.toArray());
        prev = r;
      }
    }
    links.push(lines(arr, 0x6887e0, 0.25));
  }
  const paths = [];
  for (let i = 0; i < 4; i++) {
    let points = xs.map(
      (x, j) =>
        new V(
          x,
          j === 8 ? (i - 1.5) * 0.59 : Math.sin(j * 1.75 + i * 1.53) * 0.85,
          j === 8 ? 0 : [1.43, 0.65, 1.32, 0.65, 1.12, 0.65, 0.98, 0.65][j],
        ),
    );
    const curve = new T.CatmullRomCurve3(points);
    let line = add(
      new T.Mesh(
        new T.TubeGeometry(curve, 160, 0.017, 5, false),
        new T.MeshBasicMaterial({
          color: 0xff981f,
          transparent: true,
          opacity: 0.9,
        }),
      ),
    );
    const head = glow(0xff9311, 1.16),
      core = glow(0xfffbc7, 0.4);
    const trail = add(
      new T.Mesh(
        new T.TubeGeometry(curve, 160, 0.023, 5, false),
        new T.MeshBasicMaterial({ color: 0xffe7a2 }),
      ),
    );
    paths.push({ curve, head, core, line, trail });
  }
  const plane = add(new T.Group()),
    wh = 3.95;
  let panel = new T.Mesh(
    new T.PlaneGeometry(wh, wh),
    new T.ShaderMaterial({
      transparent: true,
      side: T.DoubleSide,
      depthWrite: false,
      uniforms: { power: { value: 1 } },
      vertexShader:
        "varying vec2 v;void main(){v=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}",
      fragmentShader: `varying vec2 v;uniform float power;void main(){vec2 r=min(v,1.-v);float d=min(r.x,r.y);float a=exp(-22.*d);vec2 g=abs(fract(v*22.)-.5);float grid=smoothstep(.46,.5,max(g.x,g.y));gl_FragColor=vec4(mix(vec3(.0,.86,.86),vec3(.66,1.,1.),a*a),power*(.24+.14*v.y+.59*a+.14*grid));}`,
    }),
  );
  panel.rotation.y = pi / 2;
  plane.add(panel);
  panel.renderOrder = 5;
  for (let a of [-1, 1])
    for (let b of [0, 1]) {
      for (let r of [0.021, 0.055]) {
        let rod = new T.Mesh(
          new T.BoxGeometry(r, b ? r : wh, b ? wh : r),
          new T.MeshBasicMaterial({
            color: r < 0.03 ? 0xdfffff : 0x02dfdc,
            transparent: true,
            opacity: r < 0.03 ? 1 : 0.66,
            depthWrite: false,
          }),
        );
        rod.position.set(0, b ? (a * wh) / 2 : 0, b ? 0 : (a * wh) / 2);
        rod.renderOrder = r < 0.03 ? 8 : 7;
        plane.add(rod);
      }
    }
  const wash = shadow(0, 4.5, 0x00e4da),
    halo = glow(0x02eada, 5, 0.23);
  let dots = [];
  for (let j = 0; j < 120; j++)
    dots.push(
      random() * 0.72 - 0.36,
      (random() - 0.5) * 3.8,
      (random() - 0.5) * 3.8,
    );
  let spark = new T.BufferGeometry();
  spark.setAttribute("position", new T.Float32BufferAttribute(dots, 3));
  plane.add(
    new T.Points(
      spark,
      new T.PointsMaterial({
        size: 0.034,
        color: 0xcaffff,
        transparent: true,
        opacity: 0.85,
      }),
    ),
  );
  let aspect = 1,
    yaw = 0,
    pitch = 0,
    playing = !matchMedia("(prefers-reduced-motion: reduce)").matches,
    time = playing ? 0 : 3.5,
    last = performance.now(),
    drag = null;
  function size() {
    let w = canvas.clientWidth,
      h = canvas.clientHeight;
    if (!w || !h) return;
    aspect = w / h;
    gl.setPixelRatio(Math.min(low ? 1 : 1.7, devicePixelRatio));
    gl.setSize(w, h, false);
  }
  let mix = new C(),
    smooth = (x, a, b) => T.MathUtils.smoothstep(x, a, b);
  function render(t) {
    const phase = (t + 0.86) % 12,
      sweep = (phase / 12) * tau;
    const scan = -7.12 * Math.cos(sweep),
      power = 1 - smooth(Math.abs(scan), 6.42, 7.11);
    let az = 0.471 + 0.164 * Math.sin(sweep - 0.72) + yaw,
      el = clamp(0.295 + 0.118 * Math.cos(sweep + 0.4) + pitch, -0.72, 1.13);
    cam.position
      .set(
        -Math.sin(az) * Math.cos(el),
        Math.sin(el),
        Math.cos(az) * Math.cos(el),
      )
      .multiplyScalar(25);
    let mobile = clamp((1.3 - aspect) * 1.6, 0, 1);
    cam.up.set(0, 1, 0);
    cam.lookAt(0, 0, 0);
    cam.rotateZ(-mobile * 0.76);
    let width = 0;
    const right = new V(1, 0, 0).applyQuaternion(cam.quaternion),
      up = new V(0, 1, 0).applyQuaternion(cam.quaternion);
    for (let x of [-6.9, 6.9])
      for (let y of [-1.98, 1.98])
        for (let z of [-1.98, 1.98]) {
          let v = new V(x, y, z);
          width = Math.max(
            width,
            Math.abs(v.dot(right)) * 2.12,
            Math.abs(v.dot(up)) * 2.12 * aspect,
          );
        }
    cam.left = -width / 2;
    cam.right = width / 2;
    cam.top = width / 2 / aspect;
    cam.bottom = -cam.top;
    cam.updateProjectionMatrix();
    let expand = 1 - 0.095 * Math.pow(0.5 + 0.5 * Math.cos(sweep), 12);
    plane.position.x = scan;
    plane.visible = power > 0.01;
    plane.scale.set(1, 0.65 + 0.35 * power, 0.65 + 0.35 * power);
    panel.material.uniforms.power.value = power;
    halo.position.x = scan;
    halo.material.opacity = 0.24 * power;
    wash.position.x = scan;
    wash.material.opacity = 0.56 * power;
    levels.forEach(({ o, m, dots, outline, x, shadow, base }, k) => {
      const xx = x * expand,
        d = scan - xx,
        f = smooth(d, -0.44, 0.44),
        near = Math.exp(-d * d * 2);
      let roll =
        (1 - expand) * Math.sin(k * 0.8 + sweep) * 2.7 +
        0.055 * Math.sin(sweep * 2 + k * 0.65);
      o.rotation.x = outline.rotation.x = roll;
      o.position.x = outline.position.x = shadow.position.x = xx;
      shadow.material.opacity = dark ? 0.1 : 0.12 + 0.29 * f;
      m.opacity = 0.21 + 0.79 * f;
      m.depthWrite = f > 0.88;
      m.specular.set(f > 0.3 ? 0xabbce7 : 0x7898cf);
      outline.material.color.set(dark ? 0x6babe0 : 0x426692);
      outline.material.opacity = (dark ? 0.24 : 0.21) * (1 - f) + 0.032 * f;
      dots.forEach(({ pos, tint, phase }, i) => {
        let p = d - pos.x,
          blend = smooth(p, -0.16, 0.18);
        let wave = Math.sin(pos.y * 3 + pos.z * 2 + t * 3 + phase);
        mix
          .copy(dark ? violet : ice)
          .lerp(tint, blend)
          .lerp(cyan, Math.exp(-p * p * 14) * 0.85);
        if (blend > 0.9 && phase > 0.86)
          mix.lerp(gold, Math.pow(Math.max(0, wave), 3) * 0.9);
        o.setColorAt(i, mix);
      });
      o.instanceColor.needsUpdate = true;
      if (k < 8) {
        let l = links[k];
        l.scale.x = expand;
        l.material.opacity = 0.14 + 0.26 * f;
        l.material.color.set(
          f > 0.45 ? (dark ? 0x64ccff : 0x5871da) : 0x7591af,
        );
      }
    });
    paths.forEach(({ curve, head, core, line, trail }, i) => {
      let progress = (t / 3 + i * 0.25) % 1;
      let end = clamp((scan / expand + 6.3) / 12.5, 0, 1),
        f = progress * end;
      line.scale.x = trail.scale.x = expand;
      line.geometry.setDrawRange(0, 30 * Math.floor(end * 160));
      line.material.opacity = 0.7 * smooth(end, 0, 0.16);
      trail.geometry.setDrawRange(
        30 * Math.max(0, Math.floor(f * 160) - 9),
        30 * Math.min(9, Math.floor(f * 160)),
      );
      let v = curve.getPointAt(f);
      v.x *= expand;
      head.position.copy(v);
      core.position.copy(v);
      head.material.opacity = core.material.opacity =
        smooth(end, 0, 0.13) * Math.sin(progress * pi) ** 0.4;
    });
    gl.render(scene, cam);
  }

  let frame;
  function tick(now) {
    if (!playing) return;
    time += Math.min(0.5, (now - last) / 1000);
    last = now;
    render(time);
    frame = requestAnimationFrame(tick);
  }
  canvas.onpointerdown = (e) => {
    drag = [e.clientX, e.clientY, yaw, pitch];
    canvas.setPointerCapture(e.pointerId);
  };
  canvas.onpointermove = (e) => {
    if (!drag) return;
    yaw = drag[2] + (e.clientX - drag[0]) * 0.008;
    pitch = clamp(drag[3] + (e.clientY - drag[1]) * 0.006, -0.88, 0.72);
    render(time);
  };
  canvas.onlostpointercapture = () => (drag = null);
  canvas.onkeydown = (e) => {
    if (e.code === "Space") {
      e.preventDefault();
      playing = !playing;
      cancelAnimationFrame(frame);
      last = performance.now();
      if (playing) frame = requestAnimationFrame(tick);
      return;
    }
    if (!e.key.startsWith("Arrow")) return;
    e.preventDefault();
    yaw += (e.key === "ArrowLeft" ? -1 : e.key === "ArrowRight" ? 1 : 0) * 0.13;
    pitch = clamp(
      pitch + (e.key === "ArrowUp" ? 1 : e.key === "ArrowDown" ? -1 : 0) * 0.1,
      -0.88,
      0.72,
    );
    render(time);
  };

  const observer = new ResizeObserver(() => {
    size();
    render(time);
  });
  function dispose() {
    cancelAnimationFrame(frame);
    observer.disconnect();
    canvas.onpointerdown =
      canvas.onpointermove =
      canvas.onlostpointercapture =
      canvas.onkeydown =
        null;
    const resources = new Set([blur, mat]);
    scene.traverse((object) => {
      if (object.isInstancedMesh) resources.add(object);
      if (object.geometry && !object.isSprite) resources.add(object.geometry);
      if (object.material) resources.add(object.material);
    });
    for (const resource of resources) resource.dispose();
    gl.dispose();
  }
  try {
    size();
    render(time);
    observer.observe(canvas);
    if (playing) frame = requestAnimationFrame(tick);
  } catch (error) {
    dispose();
    throw error;
  }
  return {
    dispose,
    setDark(value) {
      dark = value;
      render(time);
    },
  };
}
