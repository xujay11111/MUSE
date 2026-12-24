/**
 * Canvas 2D Floor Plan Renderer
 *
 * Draws a top-down view of the room with walls and furniture bounding boxes.
 * Supports hover highlighting with tooltips.
 */

const FloorPlanRenderer = (() => {
  // Color palette — vivid neon spectrum
  const TYPE_COLORS = {
    bed: '#818cf8',     // indigo neon
    sofa: '#a855f7',    // vivid purple
    table: '#22d97e',   // bright green
    chair: '#fbbf24',   // gold
    desk: '#3b82f6',    // electric blue
    lamp: '#fb923c',    // orange neon
    shelf: '#22d97e',   // green
    wardrobe: '#f472b6',// hot pink
    cabinet: '#00e5ff', // cyan neon
    dresser: '#c084fc', // lavender
    mirror: '#94a3b8',  // silver
    rug: '#a78bfa',     // soft purple
    plant: '#4ade80',   // bright green
    staircase: '#f97316',// orange
    default: '#64748b',
  };

  function getObjectColor(desc) {
    const d = (desc || '').toLowerCase();
    for (const [key, color] of Object.entries(TYPE_COLORS)) {
      if (d.includes(key)) return color;
    }
    return TYPE_COLORS.default;
  }

  /**
   * Render the floor plan onto a canvas element.
   *
   * @param {HTMLCanvasElement} canvas
   * @param {object} scene - Scene data with room_envelope, objects, walls, floor
   * @param {object} [options]
   */
  function render(canvas, scene, options = {}) {
    if (!canvas || !scene) return;
    const selectedUid = options.selectedUid || null;

    const ctx = canvas.getContext('2d');
    const W = canvas.width;
    const H = canvas.height;

    // Clear
    ctx.fillStyle = '#050510';
    ctx.fillRect(0, 0, W, H);

    // Extract room bounds from floor polygon or room_envelope
    const floorPolygon = scene.floor?.polygon;
    const boundsBottom = scene.room_envelope?.bounds_bottom;

    let roomMinX, roomMaxX, roomMinZ, roomMaxZ;

    if (floorPolygon && floorPolygon.length >= 2) {
      const xs = floorPolygon.map(p => p[0]);
      const zs = floorPolygon.map(p => p[2]);
      roomMinX = Math.min(...xs);
      roomMaxX = Math.max(...xs);
      roomMinZ = Math.min(...zs);
      roomMaxZ = Math.max(...zs);
    } else if (boundsBottom && boundsBottom.length >= 2) {
      const xs = boundsBottom.map(p => p[0]);
      const zs = boundsBottom.map(p => p[2]);
      roomMinX = Math.min(...xs);
      roomMaxX = Math.max(...xs);
      roomMinZ = Math.min(...zs);
      roomMaxZ = Math.max(...zs);
    } else {
      roomMinX = -5; roomMaxX = 5;
      roomMinZ = -5; roomMaxZ = 5;
    }

    const roomW = roomMaxX - roomMinX;
    const roomH = roomMaxZ - roomMinZ;
    const padding = 50;
    const scaleX = (W - 2 * padding) / roomW;
    const scaleZ = (H - 2 * padding) / roomH;
    const scale = Math.min(scaleX, scaleZ);

    const offsetX = (W - roomW * scale) / 2;
    const offsetZ = (H - roomH * scale) / 2;

    // Transform world coords to canvas coords
    function toCanvas(x, z) {
      return [
        offsetX + (x - roomMinX) * scale,
        offsetZ + (z - roomMinZ) * scale,
      ];
    }

    // Draw grid
    ctx.strokeStyle = 'rgba(0, 229, 255, 0.04)';
    ctx.lineWidth = 1;
    const gridStep = 1; // 1 meter grid
    for (let x = Math.ceil(roomMinX); x <= Math.floor(roomMaxX); x += gridStep) {
      const [cx] = toCanvas(x, 0);
      ctx.beginPath();
      ctx.moveTo(cx, offsetZ);
      ctx.lineTo(cx, offsetZ + roomH * scale);
      ctx.stroke();
    }
    for (let z = Math.ceil(roomMinZ); z <= Math.floor(roomMaxZ); z += gridStep) {
      const [, cz] = toCanvas(0, z);
      ctx.beginPath();
      ctx.moveTo(offsetX, cz);
      ctx.lineTo(offsetX + roomW * scale, cz);
      ctx.stroke();
    }

    // Draw floor
    if (floorPolygon && floorPolygon.length >= 3) {
      ctx.beginPath();
      const [fx, fz] = toCanvas(floorPolygon[0][0], floorPolygon[0][2]);
      ctx.moveTo(fx, fz);
      for (let i = 1; i < floorPolygon.length; i++) {
        const [px, pz] = toCanvas(floorPolygon[i][0], floorPolygon[i][2]);
        ctx.lineTo(px, pz);
      }
      ctx.closePath();
      ctx.fillStyle = 'rgba(0, 229, 255, 0.04)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(0, 229, 255, 0.35)';
      ctx.lineWidth = 2;
      ctx.shadowColor = 'rgba(0, 229, 255, 0.2)';
      ctx.shadowBlur = 8;
      ctx.stroke();
      ctx.shadowBlur = 0;
    }

    // Draw walls
    ctx.strokeStyle = 'rgba(255,255,255,0.55)';
    ctx.lineWidth = 3;
    ctx.shadowColor = 'rgba(255, 255, 255, 0.15)';
    ctx.shadowBlur = 4;
    if (scene.walls) {
      for (const wall of scene.walls) {
        if (wall.segment && wall.segment.length === 2) {
          const [x1, z1] = toCanvas(wall.segment[0][0], wall.segment[0][1]);
          const [x2, z2] = toCanvas(wall.segment[1][0], wall.segment[1][1]);
          ctx.beginPath();
          ctx.moveTo(x1, z1);
          ctx.lineTo(x2, z2);
          ctx.stroke();
        }
      }
    }
    ctx.shadowBlur = 0;

    // Draw wall direction labels
    if (scene.walls) {
      ctx.font = '10px Inter, sans-serif';
      ctx.fillStyle = 'rgba(255,255,255,0.25)';
      ctx.textAlign = 'center';
      for (const wall of scene.walls) {
        if (wall.segment && wall.segment.length === 2 && wall.direction) {
          const mx = (wall.segment[0][0] + wall.segment[1][0]) / 2;
          const mz = (wall.segment[0][1] + wall.segment[1][1]) / 2;
          const [cx, cz] = toCanvas(mx, mz);
          // Offset based on direction
          let dx = 0, dz = 0;
          if (wall.direction === 'north') dz = -14;
          else if (wall.direction === 'south') dz = 14;
          else if (wall.direction === 'east') dx = 14;
          else if (wall.direction === 'west') dx = -14;
          ctx.fillText(wall.direction.toUpperCase(), cx + dx, cz + dz);
        }
      }
    }

    // Draw objects
    const objectRects = []; // For hover detection

    const objects = scene.objects || [];
    for (const obj of objects) {
      const pos = obj.pos || [0, 0, 0];
      const size = obj.size || [1, 1, 1];
      const color = getObjectColor(obj.desc);
      const isSelected = selectedUid && obj.uid === selectedUid;

      // Object bounding box in world space (x, z plane)
      const halfX = size[0] / 2;
      const halfZ = size[2] / 2;
      const cx = pos[0];
      const cz = pos[2];

      const [screenX, screenZ] = toCanvas(cx - halfX, cz - halfZ);
      const screenW = size[0] * scale;
      const screenH = size[2] * scale;

      // Fill
      ctx.fillStyle = color + (isSelected ? '55' : '30'); // With alpha
      ctx.fillRect(screenX, screenZ, screenW, screenH);

      // Border
      ctx.strokeStyle = color;
      ctx.lineWidth = isSelected ? 3 : 2;
      if (isSelected) {
        ctx.shadowColor = color;
        ctx.shadowBlur = 14;
      }
      ctx.strokeRect(screenX, screenZ, screenW, screenH);
      ctx.shadowBlur = 0;

      // Center dot
      const [dotX, dotZ] = toCanvas(cx, cz);
      ctx.beginPath();
      ctx.arc(dotX, dotZ, isSelected ? 4.5 : 3, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();

      // Label
      const label = obj.uid || '';
      if (label) {
        ctx.font = '10px Inter, sans-serif';
        ctx.fillStyle = color;
        ctx.textAlign = 'center';
        ctx.fillText(label, dotX, screenZ - 4);
      }

      objectRects.push({
        x: screenX, y: screenZ, w: screenW, h: screenH,
        obj,
        color,
        isSelected,
      });
    }

    // Store object rects for hover detection
    canvas._objectRects = objectRects;
    canvas._toCanvas = toCanvas;
    canvas._scale = scale;

    // Draw scale bar
    const scaleBarWorldLen = 1; // 1 meter
    const scaleBarPixLen = scaleBarWorldLen * scale;
    const sbX = W - padding - 10;
    const sbY = H - 20;
    ctx.strokeStyle = 'rgba(255,255,255,0.4)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(sbX - scaleBarPixLen, sbY);
    ctx.lineTo(sbX, sbY);
    ctx.stroke();
    // Endcaps
    ctx.beginPath();
    ctx.moveTo(sbX - scaleBarPixLen, sbY - 4);
    ctx.lineTo(sbX - scaleBarPixLen, sbY + 4);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(sbX, sbY - 4);
    ctx.lineTo(sbX, sbY + 4);
    ctx.stroke();
    ctx.font = '10px Inter, sans-serif';
    ctx.fillStyle = 'rgba(255,255,255,0.4)';
    ctx.textAlign = 'center';
    ctx.fillText('1m', sbX - scaleBarPixLen / 2, sbY - 6);
  }

  /**
   * Set up mouse hover events on the canvas.
   */
  function setupHover(canvas, tooltip) {
    canvas.addEventListener('mousemove', (e) => {
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;

      const rects = canvas._objectRects || [];
      let found = null;
      for (const r of rects) {
        if (mx >= r.x && mx <= r.x + r.w && my >= r.y && my <= r.y + r.h) {
          found = r;
          break;
        }
      }

      if (found) {
        canvas.style.cursor = 'pointer';
        tooltip.innerHTML = `
          <strong style="color:${found.color}">${found.obj.uid}</strong><br>
          ${found.obj.desc || 'Unknown object'}<br>
          <span style="color:#9d9db8">pos: [${(found.obj.pos || []).map(v => v.toFixed(2)).join(', ')}]</span><br>
          <span style="color:#9d9db8">size: [${(found.obj.size || []).map(v => v.toFixed(2)).join(', ')}]</span>
        `;
        tooltip.style.left = (e.clientX + 12) + 'px';
        tooltip.style.top = (e.clientY - 10) + 'px';
        tooltip.classList.add('visible');
      } else {
        canvas.style.cursor = 'default';
        tooltip.classList.remove('visible');
      }
    });

    canvas.addEventListener('mouseleave', () => {
      tooltip.classList.remove('visible');
    });
  }

  return { render, setupHover };
})();
