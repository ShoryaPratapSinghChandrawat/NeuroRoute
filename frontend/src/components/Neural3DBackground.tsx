import { useEffect, useRef } from "react";

/**
 * Full-viewport 60fps 3D WebGL-style Canvas background:
 * - Deep midnight #050611 to #080C20 atmospheric gradient
 * - Flowing 3D purple/blue/cyan dot-wave terrain (matching NeuroRoute reference)
 * - Floating luminous neural particles with subtle mouse-reactive parallax
 */
export function Neural3DBackground() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let animId = 0;
    let width = (canvas.width = window.innerWidth);
    let height = (canvas.height = window.innerHeight);

    const onResize = () => {
      width = canvas.width = window.innerWidth;
      height = canvas.height = window.innerHeight;
    };
    window.addEventListener("resize", onResize);

    let mouseX = 0;
    let mouseY = 0;
    const onMove = (e: MouseEvent) => {
      mouseX = (e.clientX / width - 0.5) * 2;
      mouseY = (e.clientY / height - 0.5) * 2;
    };
    window.addEventListener("mousemove", onMove);

    const stars = Array.from({ length: 70 }, () => ({
      x: Math.random() * 1.4 - 0.2,
      y: Math.random() * 1.1 - 0.05,
      r: Math.random() * 1.8 + 0.6,
      phase: Math.random() * Math.PI * 2,
      color: Math.random() > 0.5 ? "#933CFF" : "#35DFFF",
    }));

    let t = 0;
    const cols = 42;
    const rows = 14;

    const render = () => {
      if (!reducedMotion) t += 0.016;
      ctx.clearRect(0, 0, width, height);

      // Deep atmospheric radial lighting
      const g1 = ctx.createRadialGradient(
        width * (0.68 + mouseX * 0.04),
        height * (0.36 + mouseY * 0.04),
        20,
        width * 0.68,
        height * 0.36,
        width * 0.55,
      );
      g1.addColorStop(0, "rgba(147, 60, 255, 0.22)");
      g1.addColorStop(0.45, "rgba(52, 123, 255, 0.10)");
      g1.addColorStop(1, "rgba(5, 6, 17, 0)");
      ctx.fillStyle = g1;
      ctx.fillRect(0, 0, width, height);

      const g2 = ctx.createRadialGradient(
        width * (0.22 - mouseX * 0.03),
        height * 0.85,
        10,
        width * 0.22,
        height * 0.85,
        width * 0.45,
      );
      g2.addColorStop(0, "rgba(53, 223, 255, 0.14)");
      g2.addColorStop(1, "rgba(5, 6, 17, 0)");
      ctx.fillStyle = g2;
      ctx.fillRect(0, 0, width, height);

      // Luminous floating particles
      for (const s of stars) {
        const pulse = 0.35 + 0.55 * Math.sin(t * 1.4 + s.phase);
        const px = (s.x + mouseX * 0.015 * s.r) * width;
        const py = (s.y + mouseY * 0.015 * s.r) * height;
        ctx.globalAlpha = pulse;
        ctx.fillStyle = s.color;
        ctx.beginPath();
        ctx.arc(px, py, s.r, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.globalAlpha = 1;

      // 3D undulating purple/blue/cyan dot-wave terrain along lower horizon
      const baseY = height * 0.82;
      for (let r = 0; r < rows; r++) {
        const depth = r / rows;
        const yBase = baseY + (depth - 0.35) * height * 0.34;
        const scale = 0.55 + depth * 0.85;
        for (let c = 0; c < cols; c++) {
          const u = c / (cols - 1);
          const wave =
            Math.sin(u * 6.5 + t * 0.9 + r * 0.42) * 26 * scale +
            Math.cos(u * 4.2 - t * 0.65 + r * 0.3) * 16 * scale;
          const x = (u * 1.12 - 0.06) * width + mouseX * 22 * depth;
          const y = yBase + wave + mouseY * 14 * depth;
          const isCyan = (c + r) % 3 === 0;
          ctx.fillStyle = isCyan
            ? `rgba(53, 223, 255, ${(0.18 + depth * 0.55).toFixed(2)})`
            : `rgba(181, 107, 255, ${(0.16 + depth * 0.52).toFixed(2)})`;
          ctx.beginPath();
          ctx.arc(x, y, Math.max(1.0, 2.2 * scale), 0, Math.PI * 2);
          ctx.fill();
        }
      }

      if (!reducedMotion) {
        animId = requestAnimationFrame(render);
      }
    };

    render();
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
          opacity: 0.14,
          filter: "brightness(0.45) saturate(0.8) hue-rotate(25deg) blur(16px)",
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
