import { useEffect, useRef } from "react";

interface Node3D {
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  color: string;
}

/**
 * Interactive 60fps 3D Neural Routing Mesh rendered on a full-viewport canvas.
 * Reacts to pointer movement with smooth 3D camera rotation and animated routing pulses.
 */
export function Neural3DBackground() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let animId = 0;
    let width = (canvas.width = window.innerWidth);
    let height = (canvas.height = window.innerHeight);

    const onResize = () => {
      width = canvas.width = window.innerWidth;
      height = canvas.height = window.innerHeight;
    };
    window.addEventListener("resize", onResize);

    const colors = ["#38bdf8", "#818cf8", "#60a5fa", "#a78bfa"];
    const nodes: Node3D[] = Array.from({ length: 85 }, (_, i) => ({
      x: (Math.random() - 0.5) * 1800,
      y: (Math.random() - 0.5) * 1050,
      z: (Math.random() - 0.5) * 900,
      vx: (Math.random() - 0.5) * 0.35,
      vy: (Math.random() - 0.5) * 0.35,
      vz: (Math.random() - 0.5) * 0.35,
      color: colors[i % colors.length],
    }));

    let targetRotX = 0;
    let targetRotY = 0;
    let rotX = 0;
    let rotY = 0;
    let t = 0;

    const onMove = (e: MouseEvent) => {
      targetRotY = ((e.clientX / width) - 0.5) * 0.8;
      targetRotX = ((e.clientY / height) - 0.5) * 0.5;
    };
    window.addEventListener("mousemove", onMove);

    const render = () => {
      t += 0.008;
      rotY += (targetRotY + t * 0.25 - rotY) * 0.04;
      rotX += (targetRotX + Math.sin(t * 0.4) * 0.12 - rotX) * 0.04;

      ctx.clearRect(0, 0, width, height);

      const cosY = Math.cos(rotY);
      const sinY = Math.sin(rotY);
      const cosX = Math.cos(rotX);
      const sinX = Math.sin(rotX);
      const fov = 650;

      const projected = nodes.map((n) => {
        n.x += n.vx;
        n.y += n.vy;
        n.z += n.vz;
        if (Math.abs(n.x) > 920) n.vx *= -1;
        if (Math.abs(n.y) > 540) n.vy *= -1;
        if (Math.abs(n.z) > 480) n.vz *= -1;

        // 3D rotation around Y then X
        const x1 = n.x * cosY - n.z * sinY;
        const z1 = n.x * sinY + n.z * cosY;
        const y2 = n.y * cosX - z1 * sinX;
        const z2 = n.y * sinX + z1 * cosX;

        const scale = fov / (fov + z2 + 450);
        return {
          sx: width / 2 + x1 * scale,
          sy: height / 2 + y2 * scale,
          scale,
          z: z2,
          color: n.color,
        };
      });

      // Draw glowing 3D synaptic routing edges + animated data pulses
      for (let i = 0; i < projected.length; i++) {
        const a = projected[i];
        for (let j = i + 1; j < projected.length; j++) {
          const b = projected[j];
          const dx = a.sx - b.sx;
          const dy = a.sy - b.sy;
          const dist = Math.hypot(dx, dy);
          if (dist < 175) {
            const alpha = (1 - dist / 175) * 0.35;
            ctx.strokeStyle = `rgba(56, 189, 248, ${alpha.toFixed(3)})`;
            ctx.lineWidth = Math.max(0.6, a.scale * 1.4);
            ctx.beginPath();
            ctx.moveTo(a.sx, a.sy);
            ctx.lineTo(b.sx, b.sy);
            ctx.stroke();

            // Moving glowing packet along selected edges
            if ((i + j) % 9 === 0) {
              const p = (t * 0.9 + (i * 0.13)) % 1;
              const px = a.sx + (b.sx - a.sx) * p;
              const py = a.sy + (b.sy - a.sy) * p;
              ctx.fillStyle = "rgba(125, 211, 252, 0.9)";
              ctx.beginPath();
              ctx.arc(px, py, Math.max(1.5, a.scale * 2.6), 0, Math.PI * 2);
              ctx.fill();
            }
          }
        }
      }

      // Draw 3D depth-scaled glowing nodes
      for (const p of projected) {
        const radius = Math.max(1.8, p.scale * 4.5);
        ctx.fillStyle = p.color;
        ctx.shadowColor = p.color;
        ctx.shadowBlur = 12 * p.scale;
        ctx.beginPath();
        ctx.arc(p.sx, p.sy, radius, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.shadowBlur = 0;

      animId = requestAnimationFrame(render);
    };

    animId = requestAnimationFrame(render);
    return () => {
      cancelAnimationFrame(animId);
      window.removeEventListener("resize", onResize);
      window.removeEventListener("mousemove", onMove);
    };
  }, []);

  return (
    <>
      <video
        autoPlay
        loop
        muted
        playsInline
        aria-hidden="true"
        src="/bg-ambient.mp4"
        style={{
          position: "fixed",
          inset: 0,
          width: "100vw",
          height: "100vh",
          objectFit: "cover",
          zIndex: 0,
          opacity: 0.22,
          filter: "brightness(0.45) saturate(0.75) blur(14px)",
          pointerEvents: "none",
        }}
      />
      <canvas
        ref={canvasRef}
        aria-hidden="true"
        style={{
          position: "fixed",
          inset: 0,
          width: "100vw",
          height: "100vh",
          zIndex: 1,
          pointerEvents: "none",
        }}
      />
    </>
  );
}
