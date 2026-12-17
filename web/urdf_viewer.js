/**
 * Zero-dependency WebGL 3D URDF + Binary STL Renderer for Yahboom DOFBOT.
 * Parses /assets/urdf/dofbot.urdf, loads /assets/meshes/*.STL, computes live
 * forward kinematics (Z-up right-handed), renders Phong-shaded robot links +
 * animated S6 gripper jaws + ground grid + XYZ axes, with orbit/pan/zoom.
 */
(function (global) {
  "use strict";

  const DEG2RAD = Math.PI / 180;

  // ---------- Column-major 4x4 Matrix Math (WebGL / OpenGL convention) ----------
  function m4Identity() {
    const m = new Float32Array(16);
    m[0] = m[5] = m[10] = m[15] = 1;
    return m;
  }

  function m4Mul(a, b) {
    const out = new Float32Array(16);
    for (let col = 0; col < 4; col++) {
      const b0 = b[col * 4 + 0];
      const b1 = b[col * 4 + 1];
      const b2 = b[col * 4 + 2];
      const b3 = b[col * 4 + 3];
      out[col * 4 + 0] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
      out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
      out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
      out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
    }
    return out;
  }

  function m4Translate(x, y, z) {
    const m = m4Identity();
    m[12] = x;
    m[13] = y;
    m[14] = z;
    return m;
  }

  function m4Scale(sx, sy, sz) {
    const m = m4Identity();
    m[0] = sx;
    m[5] = sy;
    m[10] = sz;
    return m;
  }

  function m4RotateX(rad) {
    const c = Math.cos(rad), s = Math.sin(rad);
    const m = m4Identity();
    m[5] = c;  m[6] = s;
    m[9] = -s; m[10] = c;
    return m;
  }

  function m4RotateY(rad) {
    const c = Math.cos(rad), s = Math.sin(rad);
    const m = m4Identity();
    m[0] = c;  m[2] = -s;
    m[8] = s;  m[10] = c;
    return m;
  }

  function m4RotateZ(rad) {
    const c = Math.cos(rad), s = Math.sin(rad);
    const m = m4Identity();
    m[0] = c;  m[1] = s;
    m[4] = -s; m[5] = c;
    return m;
  }

  function m4FromAxisAngle(ax, ay, az, rad) {
    const len = Math.hypot(ax, ay, az) || 1;
    const x = ax / len, y = ay / len, z = az / len;
    const c = Math.cos(rad), s = Math.sin(rad), t = 1 - c;
    const m = m4Identity();
    m[0] = t * x * x + c;      m[4] = t * x * y - s * z; m[8]  = t * x * z + s * y;
    m[1] = t * x * y + s * z;  m[5] = t * y * y + c;     m[9]  = t * y * z - s * x;
    m[2] = t * x * z - s * y;  m[6] = t * y * z + s * x; m[10] = t * z * z + c;
    return m;
  }

  // URDF origin transform: T(xyz) * Rz(yaw) * Ry(pitch) * Rx(roll)
  function m4FromOrigin(xyz, rpy) {
    let m = m4Translate(xyz[0], xyz[1], xyz[2]);
    if (rpy[2]) m = m4Mul(m, m4RotateZ(rpy[2]));
    if (rpy[1]) m = m4Mul(m, m4RotateY(rpy[1]));
    if (rpy[0]) m = m4Mul(m, m4RotateX(rpy[0]));
    return m;
  }

  function m4Perspective(fovRad, aspect, near, far) {
    const f = 1.0 / Math.tan(fovRad / 2);
    const nf = 1 / (near - far);
    const m = new Float32Array(16);
    m[0] = f / aspect;
    m[5] = f;
    m[10] = (far + near) * nf;
    m[11] = -1;
    m[14] = (2 * far * near) * nf;
    return m;
  }

  function m4LookAt(eye, target, up) {
    let zx = eye[0] - target[0];
    let zy = eye[1] - target[1];
    let zz = eye[2] - target[2];
    let zLen = Math.hypot(zx, zy, zz) || 1;
    zx /= zLen; zy /= zLen; zz /= zLen;

    let xx = up[1] * zz - up[2] * zy;
    let xy = up[2] * zx - up[0] * zz;
    let xz = up[0] * zy - up[1] * zx;
    let xLen = Math.hypot(xx, xy, xz) || 1;
    xx /= xLen; xy /= xLen; xz /= xLen;

    const yx = zy * xz - zz * xy;
    const yy = zz * xx - zx * xz;
    const yz = zx * xy - zy * xx;

    const m = m4Identity();
    m[0] = xx; m[4] = xy; m[8]  = xz; m[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
    m[1] = yx; m[5] = yy; m[9]  = yz; m[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
    m[2] = zx; m[6] = zy; m[10] = zz; m[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
    return m;
  }

  // Upper 3x3 normal matrix (since our transforms are rigid rotations + translations, or uniform scale)
  function m3FromM4(m) {
    return new Float32Array([
      m[0], m[1], m[2],
      m[4], m[5], m[6],
      m[8], m[9], m[10],
    ]);
  }

  // ---------- Binary STL Parser ----------
  function parseBinarySTL(buffer) {
    const dv = new DataView(buffer);
    const triCount = dv.getUint32(80, true);
    const expectedLen = 84 + triCount * 50;
    if (buffer.byteLength < expectedLen) {
      throw new Error("STL file truncated or non-binary");
    }
    const positions = new Float32Array(triCount * 9);
    const normals = new Float32Array(triCount * 9);

    let offset = 84;
    let p = 0;
    for (let i = 0; i < triCount; i++) {
      let nx = dv.getFloat32(offset, true);
      let ny = dv.getFloat32(offset + 4, true);
      let nz = dv.getFloat32(offset + 8, true);

      const x1 = dv.getFloat32(offset + 12, true);
      const y1 = dv.getFloat32(offset + 16, true);
      const z1 = dv.getFloat32(offset + 20, true);
      const x2 = dv.getFloat32(offset + 24, true);
      const y2 = dv.getFloat32(offset + 28, true);
      const z2 = dv.getFloat32(offset + 32, true);
      const x3 = dv.getFloat32(offset + 36, true);
      const y3 = dv.getFloat32(offset + 40, true);
      const z3 = dv.getFloat32(offset + 44, true);

      // Recompute face normal if zero
      if (Math.hypot(nx, ny, nz) < 1e-5) {
        const ux = x2 - x1, uy = y2 - y1, uz = z2 - z1;
        const vx = x3 - x1, vy = y3 - y1, vz = z3 - z1;
        nx = uy * vz - uz * vy;
        ny = uz * vx - ux * vz;
        nz = ux * vy - uy * vx;
        const nLen = Math.hypot(nx, ny, nz) || 1;
        nx /= nLen; ny /= nLen; nz /= nLen;
      }

      positions[p] = x1; positions[p + 1] = y1; positions[p + 2] = z1;
      positions[p + 3] = x2; positions[p + 4] = y2; positions[p + 5] = z2;
      positions[p + 6] = x3; positions[p + 7] = y3; positions[p + 8] = z3;

      normals[p] = nx; normals[p + 1] = ny; normals[p + 2] = nz;
      normals[p + 3] = nx; normals[p + 4] = ny; normals[p + 5] = nz;
      normals[p + 6] = nx; normals[p + 7] = ny; normals[p + 8] = nz;

      p += 9;
      offset += 50;
    }
    return { positions: positions, normals: normals, vertexCount: triCount * 3 };
  }

  // Procedural unit box geometry (centered at origin, size 1x1x1) for gripper fingers
  function createBoxGeometry() {
    const faces = [
      // +Z
      { n: [0, 0, 1], v: [[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]] },
      // -Z
      { n: [0, 0, -1], v: [[0.5, -0.5, -0.5], [-0.5, -0.5, -0.5], [-0.5, 0.5, -0.5], [0.5, 0.5, -0.5]] },
      // +X
      { n: [1, 0, 0], v: [[0.5, -0.5, 0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5]] },
      // -X
      { n: [-1, 0, 0], v: [[-0.5, -0.5, -0.5], [-0.5, -0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, 0.5, -0.5]] },
      // +Y
      { n: [0, 1, 0], v: [[-0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5]] },
      // -Y
      { n: [0, -1, 0], v: [[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, -0.5, 0.5], [-0.5, -0.5, 0.5]] },
    ];
    const pos = [];
    const nor = [];
    faces.forEach((f) => {
      const idx = [0, 1, 2, 0, 2, 3];
      idx.forEach((k) => {
        pos.push(f.v[k][0], f.v[k][1], f.v[k][2]);
        nor.push(f.n[0], f.n[1], f.n[2]);
      });
    });
    return {
      positions: new Float32Array(pos),
      normals: new Float32Array(nor),
      vertexCount: pos.length / 3,
    };
  }

  // ---------- URDF Parser ----------
  function parseVec3(str, def) {
    if (!str) return def;
    const parts = str.trim().split(/\s+/).map(Number);
    return parts.length === 3 ? parts : def;
  }

  function parseURDF(xmlText, meshBaseUrl) {
    const parser = new DOMParser();
    const doc = parser.parseFromString(xmlText, "application/xml");
    const links = {};
    const joints = [];

    doc.querySelectorAll("robot > link").forEach((el) => {
      const name = el.getAttribute("name");
      const visual = el.querySelector("visual");
      let meshUrl = null;
      let color = [0.65, 0.72, 0.78, 1.0];
      let origin = { xyz: [0, 0, 0], rpy: [0, 0, 0] };

      if (visual) {
        const origEl = visual.querySelector("origin");
        if (origEl) {
          origin.xyz = parseVec3(origEl.getAttribute("xyz"), [0, 0, 0]);
          origin.rpy = parseVec3(origEl.getAttribute("rpy"), [0, 0, 0]);
        }
        const meshEl = visual.querySelector("geometry > mesh");
        if (meshEl) {
          const fn = meshEl.getAttribute("filename") || "";
          const baseName = fn.split("/").pop();
          meshUrl = meshBaseUrl + "/" + baseName;
        }
        const colorEl = visual.querySelector("material > color");
        if (colorEl) {
          const rgba = colorEl.getAttribute("rgba").trim().split(/\s+/).map(Number);
          if (rgba.length === 4) color = rgba;
        }
      }
      links[name] = { name: name, meshUrl: meshUrl, color: color, origin: origin, gpu: null };
    });

    doc.querySelectorAll("robot > joint").forEach((el) => {
      const name = el.getAttribute("name");
      const type = el.getAttribute("type");
      const parent = el.querySelector("parent").getAttribute("link");
      const child = el.querySelector("child").getAttribute("link");
      const origEl = el.querySelector("origin");
      const axisEl = el.querySelector("axis");
      const xyz = origEl ? parseVec3(origEl.getAttribute("xyz"), [0, 0, 0]) : [0, 0, 0];
      const rpy = origEl ? parseVec3(origEl.getAttribute("rpy"), [0, 0, 0]) : [0, 0, 0];
      const axis = axisEl ? parseVec3(axisEl.getAttribute("axis") || axisEl.getAttribute("xyz"), [0, 0, 1]) : [0, 0, 1];
      joints.push({
        name: name,
        type: type,
        parent: parent,
        child: child,
        originMat: m4FromOrigin(xyz, rpy),
        axis: axis,
      });
    });

    return { links: links, joints: joints };
  }

  // ---------- Shaders ----------
  const MESH_VS = `
    attribute vec3 aPos;
    attribute vec3 aNorm;
    uniform mat4 uProj;
    uniform mat4 uView;
    uniform mat4 uModel;
    uniform mat3 uNormalMat;
    varying vec3 vNormal;
    varying vec3 vWorldPos;
    void main() {
      vec4 wp = uModel * vec4(aPos, 1.0);
      vWorldPos = wp.xyz;
      vNormal = normalize(uNormalMat * aNorm);
      gl_Position = uProj * uView * wp;
    }
  `;

  const MESH_FS = `
    precision mediump float;
    uniform vec4 uColor;
    uniform vec3 uEyePos;
    varying vec3 vNormal;
    varying vec3 vWorldPos;
    void main() {
      vec3 N = normalize(vNormal);
      vec3 L1 = normalize(vec3(0.55, 0.75, 0.95));
      vec3 L2 = normalize(vec3(-0.6, -0.4, 0.45));
      vec3 V = normalize(uEyePos - vWorldPos);
      vec3 H = normalize(L1 + V);

      float hemi = 0.28 + 0.14 * (N.z * 0.5 + 0.5);
      float diff1 = max(dot(N, L1), 0.0) * 0.68;
      float diff2 = max(dot(N, L2), 0.0) * 0.28;
      float spec = pow(max(dot(N, H), 0.0), 28.0) * 0.28;

      vec3 rgb = uColor.rgb * (hemi + diff1 + diff2) + vec3(spec);
      gl_FragColor = vec4(rgb, uColor.a);
    }
  `;

  const LINE_VS = `
    attribute vec3 aPos;
    attribute vec3 aCol;
    uniform mat4 uProj;
    uniform mat4 uView;
    varying vec3 vCol;
    void main() {
      vCol = aCol;
      gl_Position = uProj * uView * vec4(aPos, 1.0);
    }
  `;

  const LINE_FS = `
    precision mediump float;
    varying vec3 vCol;
    void main() {
      gl_FragColor = vec4(vCol, 1.0);
    }
  `;

  function compileShader(gl, type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(s));
    }
    return s;
  }

  function createProgram(gl, vsSrc, fsSrc) {
    const p = gl.createProgram();
    gl.attachShader(p, compileShader(gl, gl.VERTEX_SHADER, vsSrc));
    gl.attachShader(p, compileShader(gl, gl.FRAGMENT_SHADER, fsSrc));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(p));
    }
    return p;
  }

  // ---------- Main Viewer Class ----------
  class DofbotURDFViewer {
    constructor(canvas, opts) {
      this.canvas = canvas;
      this.urdfUrl = (opts && opts.urdfUrl) || "/assets/urdf/dofbot.urdf";
      this.meshBaseUrl = (opts && opts.meshBaseUrl) || "/assets/meshes";
      this.onStatus = (opts && opts.onStatus) || function () {};
      this.onFK = (opts && opts.onFK) || function () {};

      this.gl = canvas.getContext("webgl", { antialias: true, alpha: false });
      if (!this.gl) {
        this.onStatus("当前浏览器不支持 WebGL");
        return;
      }

      // Live & displayed angles in degrees [S1..S6]
      this.targetAngles = [90, 90, 90, 90, 90, 90];
      this.displayAngles = [90, 90, 90, 90, 90, 90];

      // Orbit camera in Z-up world coordinates
      this.cam = {
        yaw: 0.72,
        pitch: 0.42,
        dist: 0.58,
        target: [0.0, -0.02, 0.16],
      };

      this.robot = null;
      this.boxGpu = null;
      this.gridGpu = null;
      this.ready = false;

      this._initGL();
      this._initControls();
      this._loadRobot();
      this._loop();
    }

    _initGL() {
      const gl = this.gl;
      this.meshProg = createProgram(gl, MESH_VS, MESH_FS);
      this.meshLoc = {
        aPos: gl.getAttribLocation(this.meshProg, "aPos"),
        aNorm: gl.getAttribLocation(this.meshProg, "aNorm"),
        uProj: gl.getUniformLocation(this.meshProg, "uProj"),
        uView: gl.getUniformLocation(this.meshProg, "uView"),
        uModel: gl.getUniformLocation(this.meshProg, "uModel"),
        uNormalMat: gl.getUniformLocation(this.meshProg, "uNormalMat"),
        uColor: gl.getUniformLocation(this.meshProg, "uColor"),
        uEyePos: gl.getUniformLocation(this.meshProg, "uEyePos"),
      };

      this.lineProg = createProgram(gl, LINE_VS, LINE_FS);
      this.lineLoc = {
        aPos: gl.getAttribLocation(this.lineProg, "aPos"),
        aCol: gl.getAttribLocation(this.lineProg, "aCol"),
        uProj: gl.getUniformLocation(this.lineProg, "uProj"),
        uView: gl.getUniformLocation(this.lineProg, "uView"),
      };

      this.boxGpu = this._uploadMesh(createBoxGeometry());
      this.gridGpu = this._buildGridAndAxes();

      gl.enable(gl.DEPTH_TEST);
      gl.clearColor(0.06, 0.08, 0.11, 1.0);
    }

    _uploadMesh(geom) {
      const gl = this.gl;
      const posBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
      gl.bufferData(gl.ARRAY_BUFFER, geom.positions, gl.STATIC_DRAW);

      const normBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, normBuf);
      gl.bufferData(gl.ARRAY_BUFFER, geom.normals, gl.STATIC_DRAW);

      return { posBuf: posBuf, normBuf: normBuf, count: geom.vertexCount };
    }

    _buildGridAndAxes() {
      const gl = this.gl;
      const pos = [];
      const col = [];
      const half = 0.35;
      const step = 0.05;
      const n = Math.round(half / step);

      for (let i = -n; i <= n; i++) {
        const v = i * step;
        const isMain = i === 0;
        const c = isMain ? [0.24, 0.31, 0.40] : [0.14, 0.18, 0.24];
        // Line parallel to X
        pos.push(-half, v, 0, half, v, 0);
        col.push(c[0], c[1], c[2], c[0], c[1], c[2]);
        // Line parallel to Y
        pos.push(v, -half, 0, v, half, 0);
        col.push(c[0], c[1], c[2], c[0], c[1], c[2]);
      }

      // World origin RGB axes (length 12cm)
      const L = 0.12;
      // X red
      pos.push(0, 0, 0.001, L, 0, 0.001);
      col.push(0.95, 0.32, 0.32, 0.95, 0.32, 0.32);
      // Y green
      pos.push(0, 0, 0.001, 0, L, 0.001);
      col.push(0.26, 0.82, 0.42, 0.26, 0.82, 0.42);
      // Z blue
      pos.push(0, 0, 0.001, 0, 0, L + 0.001);
      col.push(0.32, 0.62, 1.0, 0.32, 0.62, 1.0);

      const posBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(pos), gl.STATIC_DRAW);

      const colBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, colBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(col), gl.STATIC_DRAW);

      return { posBuf: posBuf, colBuf: colBuf, count: pos.length / 3 };
    }

    _initControls() {
      let dragging = false;
      let mode = "orbit";
      let lastX = 0, lastY = 0;

      this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());

      this.canvas.addEventListener("mousedown", (e) => {
        dragging = true;
        mode = (e.button === 2 || e.shiftKey) ? "pan" : "orbit";
        lastX = e.clientX;
        lastY = e.clientY;
      });

      window.addEventListener("mouseup", () => { dragging = false; });

      window.addEventListener("mousemove", (e) => {
        if (!dragging) return;
        const dx = e.clientX - lastX;
        const dy = e.clientY - lastY;
        lastX = e.clientX;
        lastY = e.clientY;

        if (mode === "orbit") {
          this.cam.yaw -= dx * 0.008;
          this.cam.pitch = Math.max(-1.45, Math.min(1.45, this.cam.pitch + dy * 0.008));
        } else {
          const scale = this.cam.dist * 0.0015;
          const rightX = -Math.sin(this.cam.yaw);
          const rightY = Math.cos(this.cam.yaw);
          this.cam.target[0] -= rightX * dx * scale;
          this.cam.target[1] -= rightY * dx * scale;
          this.cam.target[2] += dy * scale;
        }
      });

      this.canvas.addEventListener("wheel", (e) => {
        e.preventDefault();
        const factor = e.deltaY > 0 ? 1.1 : 0.9;
        this.cam.dist = Math.max(0.22, Math.min(1.8, this.cam.dist * factor));
      }, { passive: false });
    }

    setViewPreset(preset) {
      this.cam.target = [0.0, -0.02, 0.16];
      if (preset === "front") {
        this.cam.yaw = Math.PI / 2;
        this.cam.pitch = 0.08;
        this.cam.dist = 0.56;
      } else if (preset === "side") {
        this.cam.yaw = 0.0;
        this.cam.pitch = 0.08;
        this.cam.dist = 0.56;
      } else if (preset === "top") {
        this.cam.yaw = Math.PI / 2;
        this.cam.pitch = 1.42;
        this.cam.dist = 0.62;
      } else {
        this.cam.yaw = 0.72;
        this.cam.pitch = 0.42;
        this.cam.dist = 0.58;
      }
    }

    setAngles(anglesDeg) {
      if (!anglesDeg || anglesDeg.length < 6) return;
      for (let i = 0; i < 6; i++) {
        if (anglesDeg[i] !== null && anglesDeg[i] !== undefined) {
          this.targetAngles[i] = Number(anglesDeg[i]);
        }
      }
    }

    async _loadRobot() {
      try {
        this.onStatus("正在加载 URDF 与 3D STL 模型...");
        const resp = await fetch(this.urdfUrl);
        if (!resp.ok) throw new Error("URDF HTTP " + resp.status);
        const xmlText = await resp.text();
        this.robot = parseURDF(xmlText, this.meshBaseUrl);

        const linkList = Object.values(this.robot.links);
        let loaded = 0;
        await Promise.all(linkList.map(async (link) => {
          if (!link.meshUrl) return;
          const mResp = await fetch(link.meshUrl);
          if (!mResp.ok) throw new Error("STL HTTP " + mResp.status + " (" + link.name + ")");
          const buf = await mResp.arrayBuffer();
          const geom = parseBinarySTL(buf);
          link.gpu = this._uploadMesh(geom);
          loaded++;
          this.onStatus("加载 3D 模型 (" + loaded + "/" + linkList.length + ")...");
        }));

        this.ready = true;
        this.onStatus("URDF 3D 模型就绪（左键旋转 / 右键平移 / 滚轮缩放）");
      } catch (err) {
        this.onStatus("3D 模型加载失败: " + err.message);
      }
    }

    _computeFK() {
      const mats = {};
      mats["base_link"] = m4Identity();
      if (!this.robot) return mats;

      const jointMap = {
        joint1: (this.displayAngles[0] - 90) * DEG2RAD,
        joint2: (this.displayAngles[1] - 90) * DEG2RAD,
        joint3: (this.displayAngles[2] - 90) * DEG2RAD,
        joint4: (this.displayAngles[3] - 90) * DEG2RAD,
        joint5: (this.displayAngles[4] - 90) * DEG2RAD,
      };

      this.robot.joints.forEach((j) => {
        const parentMat = mats[j.parent] || m4Identity();
        const q = jointMap[j.name] || 0;
        const rot = m4FromAxisAngle(j.axis[0], j.axis[1], j.axis[2], q);
        mats[j.child] = m4Mul(m4Mul(parentMat, j.originMat), rot);
      });

      return mats;
    }

    _drawMesh(gpu, modelMat, color) {
      const gl = this.gl;
      const loc = this.meshLoc;
      gl.uniformMatrix4fv(loc.uModel, false, modelMat);
      gl.uniformMatrix3fv(loc.uNormalMat, false, m3FromM4(modelMat));
      gl.uniform4fv(loc.uColor, color);

      gl.bindBuffer(gl.ARRAY_BUFFER, gpu.posBuf);
      gl.enableVertexAttribArray(loc.aPos);
      gl.vertexAttribPointer(loc.aPos, 3, gl.FLOAT, false, 0, 0);

      gl.bindBuffer(gl.ARRAY_BUFFER, gpu.normBuf);
      gl.enableVertexAttribArray(loc.aNorm);
      gl.vertexAttribPointer(loc.aNorm, 3, gl.FLOAT, false, 0, 0);

      gl.drawArrays(gl.TRIANGLES, 0, gpu.count);
    }

    _render() {
      const gl = this.gl;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
      const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
      if (this.canvas.width !== w || this.canvas.height !== h) {
        this.canvas.width = w;
        this.canvas.height = h;
      }
      gl.viewport(0, 0, w, h);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

      // Smooth interpolation toward live telemetry angles
      for (let i = 0; i < 6; i++) {
        this.displayAngles[i] += (this.targetAngles[i] - this.displayAngles[i]) * 0.35;
      }

      const cosP = Math.cos(this.cam.pitch);
      const eye = [
        this.cam.target[0] + this.cam.dist * cosP * Math.cos(this.cam.yaw),
        this.cam.target[1] + this.cam.dist * cosP * Math.sin(this.cam.yaw),
        this.cam.target[2] + this.cam.dist * Math.sin(this.cam.pitch),
      ];
      const proj = m4Perspective(40 * DEG2RAD, w / h, 0.01, 10.0);
      const view = m4LookAt(eye, this.cam.target, [0, 0, 1]);

      // 1. Draw Ground Grid & Axes
      gl.useProgram(this.lineProg);
      gl.uniformMatrix4fv(this.lineLoc.uProj, false, proj);
      gl.uniformMatrix4fv(this.lineLoc.uView, false, view);

      gl.bindBuffer(gl.ARRAY_BUFFER, this.gridGpu.posBuf);
      gl.enableVertexAttribArray(this.lineLoc.aPos);
      gl.vertexAttribPointer(this.lineLoc.aPos, 3, gl.FLOAT, false, 0, 0);

      gl.bindBuffer(gl.ARRAY_BUFFER, this.gridGpu.colBuf);
      gl.enableVertexAttribArray(this.lineLoc.aCol);
      gl.vertexAttribPointer(this.lineLoc.aCol, 3, gl.FLOAT, false, 0, 0);
      gl.drawArrays(gl.LINES, 0, this.gridGpu.count);

      // 2. Draw URDF Links + Procedural Gripper Fingers (S6)
      if (this.ready && this.robot) {
        const mats = this._computeFK();

        gl.useProgram(this.meshProg);
        gl.uniformMatrix4fv(this.meshLoc.uProj, false, proj);
        gl.uniformMatrix4fv(this.meshLoc.uView, false, view);
        gl.uniform3fv(this.meshLoc.uEyePos, eye);

        Object.values(this.robot.links).forEach((link) => {
          if (!link.gpu) return;
          const m = mats[link.name] || m4Identity();
          const visMat = m4Mul(m, m4FromOrigin(link.origin.xyz, link.origin.rpy));
          this._drawMesh(link.gpu, visMat, link.color);
        });

        // Procedural S6 Gripper Jaws attached to link5
        const link5Mat = mats["link5"];
        if (link5Mat) {
          // Report live FK end-effector (link5 origin) in mm
          this.onFK({
            x: link5Mat[12] * 1000,
            y: link5Mat[13] * 1000,
            z: link5Mat[14] * 1000,
          });

          // S6: 0°..180° -> map to jaw opening gap (mm)
          const s6 = Math.max(0, Math.min(180, this.displayAngles[5]));
          // On DOFBOT, larger S6 closes gripper; smaller opens it (user can observe live!)
          const openRatio = 1.0 - s6 / 180.0;
          const halfGap = 0.006 + openRatio * 0.026; // 6mm..32mm each side
          const jawColor = [0.22, 0.72, 0.96, 1.0];

          const leftJaw = m4Mul(
            link5Mat,
            m4Mul(m4Translate(-halfGap, 0.004, 0.095), m4Scale(0.007, 0.014, 0.042))
          );
          const rightJaw = m4Mul(
            link5Mat,
            m4Mul(m4Translate(halfGap, 0.004, 0.095), m4Scale(0.007, 0.014, 0.042))
          );
          this._drawMesh(this.boxGpu, leftJaw, jawColor);
          this._drawMesh(this.boxGpu, rightJaw, jawColor);
        }
      }
    }

    _loop() {
      this._render();
      requestAnimationFrame(() => this._loop());
    }
  }

  global.DofbotURDFViewer = DofbotURDFViewer;
})(window);
