// Render the same GLB as the offline viewer at exact frame times.
const { spawn } = require('node:child_process')
const { once } = require('node:events')
const { mkdir } = require('node:fs/promises')
const path = require('node:path')
const { pipeline } = require('node:stream/promises')
const { pathToFileURL } = require('node:url')
const { chromium } = require('playwright')
const rebuild = path.resolve(__dirname, '..', '..', 'work', 'rebuild')
const fps = 60

async function* frames(page, count) {
  for (let i = 0; i < count; i++) {
    const data = await page.evaluate(async (time) => {
      const canvas = film(time)
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/png'))
      return new Uint8Array(await blob.arrayBuffer()).toBase64()
    }, i / fps)
    yield Buffer.from(data, 'base64')
  }
}

async function render(page, shot) {
  const seconds = await page.evaluate(stage, shot)
  const [command, ...args] = process.argv.includes('--wsl') ? ['wsl.exe', '--exec', 'ffmpeg'] : ['ffmpeg']
  const encoder = spawn(command, [
    ...args, '-hide_banner', '-loglevel', 'error', '-y',
    '-f', 'image2pipe', '-vcodec', 'png', '-framerate', String(fps), '-i', 'pipe:0', '-an',
    '-vf', 'scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p',
    '-c:v', 'libx264', '-threads', '9', '-crf', '15', '-preset', 'medium',
    '-x264-params', 'keyint=120:min-keyint=60:deblock=0,0',
    '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
    '-movflags', '+faststart', '-video_track_timescale', '60000',
    '-metadata', 'title=White Dragon — ' + shot.title,
    '-metadata', 'comment=Character design by ZipZipPipe',
    'renders/' + shot.name + '.mp4',
  ], { cwd: rebuild, stdio: ['pipe', 'ignore', 'inherit'], windowsHide: true })
  const [[code]] = await Promise.all([
    once(encoder, 'close'),
    pipeline(frames(page, seconds * fps), encoder.stdin),
  ])
  if (code !== 0) throw new Error('FFmpeg exited with ' + code)
  console.log(shot.name + '.mp4', seconds * fps, 'frames')
}

async function main() {
  const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--enable-webgl'] })
  try {
    const page = await browser.newPage({
      offline: true,
      reducedMotion: 'reduce',
      viewport: { width: 1440, height: 960 },
    })
    await page.goto(pathToFileURL(path.join(rebuild, 'WhiteDragon.html')).href)
    if (!(await page.locator('#status').evaluate((e) => e.hidden)))
      throw Error(await page.locator('#status').textContent())
    await mkdir(path.join(rebuild, 'renders'), { recursive: true })
    await render(page, { name: 'idle', title: 'Idle', width: 1920, height: 1080 })
    await render(page, { name: 'turntable', title: 'Turntable', width: 1440, height: 1800 })
  } finally {
    await browser.close()
  }
}

// This function runs inside WhiteDragon.html. Draw the sky once in a 1080-unit
// coordinate system, then composite the live WebGL frame between particle layers.
async function stage({ name, width, height }) {
  const full = name === 'turntable',
    seconds = draw.duration * (full ? 2 : 1)
  await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))
  const tau = 2 * Math.PI,
    { sin, cos, abs, pow, PI } = Math
  const W = width,
    H = height,
    scale = H / 1080,
    w = W / scale,
    h = 1080
  const surface = (x = W, y = H) => {
    let c = document.createElement('canvas')
    c.width = x
    c.height = y
    return c
  }
  const result = surface(),
    ctx = result.getContext('2d', { alpha: false })
  const bg = surface(),
    sky = bg.getContext('2d', { alpha: false })
  canvas.style.width = W + 'px'
  canvas.style.height = H + 'px'
  let seed = 930815
  const rand = () => {
    seed = (1664525 * seed + 1013904223) >>> 0
    return seed / 4294967296
  }
  function fill(c, g, x = 0, y = 0, sx = w, sy = h) {
    c.fillStyle = g
    c.fillRect(x, y, sx, sy)
  }
  function grad(c, stops, y0 = 0, y1 = h) {
    let g = c.createLinearGradient(0, y0, 0, y1)
    for (const [a, b] of stops) g.addColorStop(a, b)
    return g
  }
  function glow(c, x, y, rx, ry, color, alpha = 1) {
    c.save()
    c.translate(x, y)
    c.scale(rx, ry)
    c.globalAlpha *= alpha
    let g = c.createRadialGradient(0, 0, 0, 0, 0, 1)
    g.addColorStop(0, color)
    g.addColorStop(0.35, color + 'a4')
    g.addColorStop(0.72, color + '32')
    g.addColorStop(1, color + '00')
    fill(c, g, -1, -1, 2, 2)
    c.restore()
  }
  function arc(c, x, y, r, color, line = 1, start = 0, end = tau) {
    c.beginPath()
    c.arc(x, y, r, start, end)
    c.strokeStyle = color
    c.lineWidth = line
    c.stroke()
  }
  function star(c, x, y, r, col) {
    c.save()
    c.translate(x, y)
    c.scale(r, r * 1.27)
    c.beginPath()
    c.moveTo(0, -1)
    for (let i = 0; i < 4; i++) {
      c.quadraticCurveTo(0.076, -0.072, 1, 0)
      c.rotate(PI / 2)
    }
    c.fillStyle = col
    c.fill()
    c.restore()
  }
  function disc(c, x, y, r, color) {
    c.beginPath()
    c.arc(x, y, r, 0, tau)
    c.fillStyle = color
    c.fill()
  }
  sky.scale(scale, scale)
  fill(
    sky,
    grad(sky, [
      [0, '#111332'],
      [0.3, '#2c315f'],
      [0.6, '#7065a1'],
      [0.79, '#c4aad0'],
      [1, '#292048'],
    ]),
  )
  glow(sky, w * 0.42, h * 0.43, w * 0.64, h * 0.7, '#6c5aae', 0.72)
  glow(sky, 0.02 * w, 0.36 * h, w * 0.53, 0.65 * h, '#194583', 0.85)
  glow(sky, 0.83 * w, 0.65 * h, w * 0.5, 0.48 * h, '#c778af', 0.48)
  glow(sky, w * 0.54, h * 0.56, w * 0.38, h * 0.41, '#f7e8ff', 0.35)
  // Multiple feathered curtains across the night sky.
  sky.globalCompositeOperation = 'screen'
  for (let k = 0; k < 3; k++) {
    const stripe = surface(Math.round(w), h),
      c = stripe.getContext('2d')
    for (let i = -206; i <= w + 201; i++) {
      const x = i / w,
        y =
          255 + k * 122 + 86 * sin(x * 6.8 + k) + 46 * cos(9 * x + 1.8 * k) + 27 * sin(12 * x + 2) + 175 * x
      const power = 0.1 + 0.64 * pow(0.5 + 0.5 * sin(x * 20 + k * 0.8), 2) + 0.13 * rand()
      const tint = ['#83dbff', '#9ef8ff', '#eab6fa'][k]
      const g = c.createLinearGradient(i - 80, y - 365, i, y + 39)
      for (const [p, a] of [
        [0, '00'],
        [0.51, '22'],
        [0.83, '66'],
        [0.92, '92'],
        [1, '00'],
      ])
        g.addColorStop(p, tint + a)
      c.globalAlpha = power
      c.strokeStyle = g
      c.lineWidth = 1.6
      c.beginPath()
      c.moveTo(i - 80, y - 365)
      c.lineTo(i, y + 25)
      c.stroke()
    }
    sky.globalAlpha = k === 0 ? 0.51 : 0.36
    sky.filter = 'blur(16px)'
    sky.drawImage(stripe, 0, 0)
    sky.filter = 'none'
  }
  sky.globalAlpha = 1
  sky.globalCompositeOperation = 'source-over'
  for (let i = 0; i < (2300 * w) / 1920; i++) {
    const x = rand() * w,
      y = rand() * h * 0.77,
      a = (0.6 + 0.4 * rand()) * (1 - y / h),
      r = 0.18 + rand() ** 5 * 1.07
    sky.globalAlpha = a
    disc(sky, x, y, r, '#ede9ff')
    if (r > 1.1) glow(sky, x, y, 8, 8, '#c6d7ff', 0.28)
  }
  sky.globalAlpha = 1
  const horizon = full ? 815 : 911
  // Distant ridgelines with lavender mist between the ranges.
  const hills = surface(),
    hill = hills.getContext('2d')
  hill.scale(scale, scale)
  for (let layer = 0; layer < 4; layer++) {
    let yPrev = 0
    hill.beginPath()
    hill.moveTo(-4, h)
    for (let i = -4; i <= w + 4; i++) {
      const x = i / w,
        edge = abs(2 * x - 1)
      let y = horizon - 190 + 46 * layer + 83 * (1 - edge)
      for (let j = 0; j < 9; j++) {
        const a = x * 6.6 * 1.93 ** j,
          phase = layer * 5 + j * 21 + 7
        y += 41 * 0.553 ** j * (sin(a + phase) + 0.59 * sin(a * 0.77 + phase * 3))
      }
      yPrev = 0.86 * yPrev + 0.14 * (rand() - 0.5) * 6
      hill.lineTo(i, y + yPrev)
    }
    hill.lineTo(w + 4, h)
    hill.closePath()
    hill.fillStyle = grad(
      hill,
      [
        [0, ['#8379b9', '#69649b', '#4f4d82', '#313557'][layer]],
        [1, ['#f3d9ed', '#dfc7e5', '#c3abd4', '#746798'][layer]],
      ],
      horizon - 220 + layer * 45,
      horizon + 14,
    )
    hill.fill()
  }
  sky.save()
  sky.filter = full ? 'blur(2px)' : 'blur(6px)'
  sky.drawImage(hills, 0, 0, w, h)
  sky.restore()
  glow(sky, w * 0.24, horizon - 51, w * 0.46, 103, '#f9e4ff', 0.32)
  fill(
    sky,
    grad(
      sky,
      [
        [0, '#ae99c7'],
        [0.1, '#716599'],
        [0.47, '#434278'],
        [1, '#191c44'],
      ],
      horizon,
      h,
    ),
    0,
    horizon,
    w,
    h - horizon,
  )
  for (let i = 0; i < 2450; i++) {
    const x = w * rand(),
      d = rand() ** 2,
      y = horizon + (h - horizon) * d
    const a = rand() * 0.18,
      r = (1.4 + rand() * 62) * (d + 0.15)
    sky.globalAlpha = a
    glow(sky, x, y, r, 0.45 + rand() * 1.15, i % 4 ? '#e8ccf5' : '#181642')
  }
  sky.globalAlpha = 1
  glow(sky, w * 0.5, horizon, w * 0.43, 32, '#eedcfa', 0.26)
  if (full) {
    glow(sky, w * 0.5, 1034, 315, 31, '#151336', 0.92)
    glow(sky, w * 0.5, 1039, 167, 9, '#100c2a', 0.82)
  }
  const vignette = sky.createRadialGradient(
    w * 0.5,
    h * 0.45,
    90,
    w * 0.5,
    h * 0.45,
    Math.hypot(w, h) * 0.59,
  )
  vignette.addColorStop(0, '#16102600')
  vignette.addColorStop(0.55, '#0f0a2a34')
  vignette.addColorStop(1, '#07051a99')
  fill(sky, vignette)
  const sparks = Array.from({ length: full ? 125 : 191 }, (_, i) => ({
    x: rand(),
    y: rand(),
    r: 0.44 + rand() ** 3 * 2.16,
    phase: rand() * tau,
    rate: 1 + Math.floor(rand() * 3),
    color: i % 4 ? '#e3f2ff' : '#ffe0cb',
  }))
  const flakes = Array.from({ length: full ? 23 : 36 }, (_, i) => ({
    x: rand(),
    y: rand(),
    r: 2 + rand() ** 2 * 9,
    phase: rand() * tau,
    rate: 1 + Math.floor(rand() * 2),
    front: i % 4 === 0,
  }))
  function celestial(c, time) {
    const p = (tau * time) / seconds
    c.save()
    c.translate(w / 2 + 10 * sin(p), full ? 421 : 570)
    const radius = full ? 369 : 508
    c.scale(radius / 505, radius / 505)
    c.rotate(0.034 * sin(p))
    arc(c, 0, 0, 492, '#dddfff6c', 1.12)
    arc(c, 0, 0, 496, '#b3cffe50', 0.56)
    arc(c, 0, 0, 534, '#ede0fd35', 0.7)
    for (let i = 0; i < 12; i++) {
      c.save()
      c.rotate((i * tau) / 12)
      arc(c, 0, 0, 517, '#eee5ffc4', 0.78, -0.185, 0.185)
      for (let j = -10; j <= 10; j++) {
        c.save()
        c.rotate(j * 0.0218)
        const r = j % 5 ? 2.5 : 6
        fill(c, '#f7e9ff8c', 506, -0.47, r, 0.94)
        c.restore()
      }
      c.translate(517, 0)
      c.rotate(PI * 0.5)
      const a = 0.73 + 0.23 * cos(3 * p + i)
      glow(c, 0, 0, 57, 64, '#a3dcff', 0.44 * a)
      star(c, 0, 0, i % 3 === 0 ? 16 : 8, '#ffe6cd')
      if (i % 3 === 0) {
        c.beginPath()
        c.moveTo(0, -33)
        c.lineTo(14, 0)
        c.lineTo(0, 33)
        c.lineTo(-14, 0)
        c.closePath()
        c.strokeStyle = '#fee9cde6'
        c.lineWidth = 0.98
        c.stroke()
        star(c, 0, 0, 8, '#ffffff')
        disc(c, 0, -43, 2.34, '#ffeedf')
        disc(c, 0, 43, 2.34, '#ffeedf')
      }
      c.restore()
    }
    c.restore()
    c.save()
    c.globalCompositeOperation = 'screen'
    for (let { x, y, r, phase, rate, color } of sparks) {
      const drift = phase + p * rate
      const px = x * w + 14 * cos(drift),
        py = y * h + 22 * sin(drift)
      let a = 0.15 + 0.69 * pow(0.5 + 0.5 * cos(drift * 2 + phase), 2)
      c.globalAlpha = a
      glow(c, px, py, r * 8, r * 8, color, 0.43)
      if (r > 2.2) star(c, px, py, r * 2.55, color)
      else disc(c, px, py, r, color)
    }
    c.restore()
  }
  function snow(c, time, front) {
    const p = time / seconds
    c.save()
    c.globalCompositeOperation = 'screen'
    for (let s of flakes) {
      if (front !== s.front) continue
      const f = (s.y + p * s.rate) % 1,
        b = s.phase + s.rate * p * tau
      const x = s.x * w + 61 * cos(b) + 19 * sin(2 * b),
        y = h * (1.12 - f * 1.24)
      let a = pow(sin(f * PI), 2) * (0.44 + 0.28 * cos(3 * b + s.phase))
      if (front) a *= Math.min(1, Math.max(0, (abs(x - w / 2) - 0.18 * h) / 180))
      c.globalAlpha = a
      const radius = s.r * (front ? 1.45 : 0.74)
      glow(c, x, y, radius * 2, radius * 2, '#bedbff')
      if (!front) {
        disc(c, x, y, radius * 0.34, '#edf7ff')
      } else {
        glow(c, x, y, radius, radius, '#ffefdf', 0.5)
      }
    }
    c.restore()
  }
  globalThis.film = (time) => {
    const p = (tau * time) / seconds
    // Slow near the front and back. The portrait gently tracks the head turn.
    const a = full ? (360 * time) / seconds - 15 * sin(2 * p) : 4.8 + 6.8 * cos(p + 0.34)
    const pitch = full ? 1.15 : 1.6 + 0.85 * sin(p - 0.46)
    const x = full ? 0 : 8 * cos(p)
    const y = full ? 2200 : 657 + 63 * cos(p + 0.42)
    const z = full ? -412 : 38
    const frameHeight = full ? 4860 : 1438 + 157 * cos(p + 0.42)
    draw(
      {
        time: time % draw.duration,
        yaw: a,
        pitch,
        x,
        y,
        z,
        zoom: 1,
        panX: 0,
        panY: 0,
        compare: false,
        clay: false,
      },
      frameHeight,
    )
    ctx.save()
    ctx.scale(scale, scale)
    ctx.drawImage(bg, 0, 0, w, h)
    celestial(ctx, time)
    snow(ctx, time, false)
    if (full) {
      const yGround =
        h * (0.5 + (4408 - y + (-z - 35) * cos((a * PI) / 180) * sin((pitch * PI) / 180)) / frameHeight)
      for (let i = 0; i < 3; i++) {
        const t = ((p / tau) * 2 + i / 3) % 1
        ctx.save()
        ctx.translate(w / 2, yGround - 9)
        ctx.scale(1, 0.083)
        ctx.globalAlpha = sin(t * PI) * 0.28
        arc(ctx, 0, 0, 202 + t * 215, '#f0e7ff', 2.8)
        ctx.restore()
      }
      glow(ctx, w / 2 - sin((a * PI) / 180) * 90, yGround + 1, 243, 18, '#110b28', 0.96)
    }
    ctx.imageSmoothingEnabled = true
    ctx.imageSmoothingQuality = 'high'
    ctx.drawImage(canvas, 0, 0, w, h)
    snow(ctx, time, true)
    ctx.restore()
    return result
  }
  return seconds
}

main().catch((error) => {
  console.error(error)
  process.exitCode = 1
})
