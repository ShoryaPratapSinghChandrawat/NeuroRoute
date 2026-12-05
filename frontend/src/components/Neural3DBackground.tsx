import { useEffect, useRef } from "react";

declare global {
  interface Window {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    THREE?: any;
  }
}

/**
 * Full-viewport Three.js WebGL 3D Universe (matching the NeuroRoute cinematic reference):
 * - FogExp2 midnight atmosphere (#050611)
 * - AdditiveBlending 3D undulating purple/blue/cyan particle wave terrain
 * - 3D luminous starfield with mouse-reactive camera parallax
 * - Layered with atmospheric radial aurora vignette & subtle 1080p looping ambient video
 */
export function Neural3DBackground() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const THREE = window.THREE;
    if (!canvas || !THREE) return;

    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const isMobile = window.innerWidth < 768;

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x050611, 0.016);

    const camera = new THREE.PerspectiveCamera(
      58,
      window.innerWidth / window.innerHeight,
      0.1,
      200,
    );
    camera.position.set(0, 8.5, 28);
    camera.lookAt(0, -1, 0);

    const renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: !isMobile,
      alpha: true,
      powerPreference: "high-performance",
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);

    // Soft radial glow sprite texture
    const spriteCanvas = document.createElement("canvas");
    spriteCanvas.width = 64;
    spriteCanvas.height = 64;
    const sctx = spriteCanvas.getContext("2d");
    if (sctx) {
      const grad = sctx.createRadialGradient(32, 32, 2, 32, 32, 30);
      grad.addColorStop(0, "rgba(255,255,255,1)");
      grad.addColorStop(0.35, "rgba(255,255,255,0.65)");
      grad.addColorStop(1, "rgba(255,255,255,0)");
      sctx.fillStyle = grad;
      sctx.fillRect(0, 0, 64, 64);
    }
    const particleTex = new THREE.CanvasTexture(spriteCanvas);

    // 3D Undulating Wave Terrain (purple -> blue -> cyan)
    const cols = isMobile ? 48 : 88;
    const rows = isMobile ? 28 : 48;
    const count = cols * rows;
    const positions = new Float32Array(count * 3);
    const colors = new Float32Array(count * 3);
    const cPurple = new THREE.Color(0x933cff);
    const cBlue = new THREE.Color(0x347bff);
    const cCyan = new THREE.Color(0x35dfff);

    let idx = 0;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const u = c / (cols - 1) - 0.5;
        const v = r / (rows - 1) - 0.5;
        positions[idx * 3] = u * 86;
        positions[idx * 3 + 1] = -8;
        positions[idx * 3 + 2] = v * 58;

        const col = new THREE.Color().copy(cPurple).lerp(cBlue, (u + 0.5)).lerp(cCyan, (v + 0.5) * 0.65);
        colors[idx * 3] = col.r;
        colors[idx * 3 + 1] = col.g;
        colors[idx * 3 + 2] = col.b;
        idx++;
      }
    }

    const waveGeo = new THREE.BufferGeometry();
    waveGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    waveGeo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    const waveMat = new THREE.PointsMaterial({
      size: isMobile ? 0.55 : 0.48,
      map: particleTex,
      vertexColors: true,
      transparent: true,
      opacity: 0.85,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const wavePoints = new THREE.Points(waveGeo, waveMat);
    scene.add(wavePoints);

    // Deep-space 3D starfield
    const starCount = isMobile ? 160 : 340;
    const starPos = new Float32Array(starCount * 3);
    const starCol = new Float32Array(starCount * 3);
    for (let i = 0; i < starCount; i++) {
      starPos[i * 3] = (Math.random() - 0.5) * 110;
      starPos[i * 3 + 1] = (Math.random() - 0.35) * 55;
      starPos[i * 3 + 2] = (Math.random() - 0.5) * 80;
      const sc = Math.random() > 0.5 ? cCyan : cPurple;
      starCol[i * 3] = sc.r;
      starCol[i * 3 + 1] = sc.g;
      starCol[i * 3 + 2] = sc.b;
    }
    const starGeo = new THREE.BufferGeometry();
    starGeo.setAttribute("position", new THREE.BufferAttribute(starPos, 3));
    starGeo.setAttribute("color", new THREE.BufferAttribute(starCol, 3));
    const starMat = new THREE.PointsMaterial({
      size: 0.42,
      map: particleTex,
      vertexColors: true,
      transparent: true,
      opacity: 0.72,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const starField = new THREE.Points(starGeo, starMat);
    scene.add(starField);

    let mouseX = 0;
    let mouseY = 0;
    const onMove = (e: MouseEvent) => {
      mouseX = (e.clientX / window.innerWidth - 0.5) * 2;
      mouseY = (e.clientY / window.innerHeight - 0.5) * 2;
    };
    window.addEventListener("mousemove", onMove);

    const onResize = () => {
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    };
    window.addEventListener("resize", onResize);

    let animId = 0;
    let t = 0;
    const posAttr = waveGeo.attributes.position;

    const animate = () => {
      if (!reducedMotion) t += 0.016;
      for (let i = 0; i < count; i++) {
        const x = posAttr.getX(i);
        const z = posAttr.getZ(i);
        const y =
          -7.5 +
          Math.sin(x * 0.14 + t * 0.85) * 2.1 +
          Math.cos(z * 0.18 - t * 0.65) * 1.6;
        posAttr.setY(i, y);
      }
      posAttr.needsUpdate = true;

      starField.rotation.y = t * 0.02;
      camera.position.x += (mouseX * 3.2 - camera.position.x) * 0.03;
      camera.position.y += (8.5 - mouseY * 1.8 - camera.position.y) * 0.03;
      camera.lookAt(0, -1, 0);

      renderer.render(scene, camera);
      if (!reducedMotion) animId = requestAnimationFrame(animate);
    };

    animate();

    return () => {
      cancelAnimationFrame(animId);
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("resize", onResize);
      renderer.dispose();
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
          opacity: 0.12,
          filter: "brightness(0.4) saturate(0.8) hue-rotate(25deg) blur(16px)",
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
      <div
        aria-hidden="true"
        style={{
          position: "fixed",
          inset: 0,
          zIndex: 1,
          pointerEvents: "none",
          background:
            "radial-gradient(circle at 68% 36%, rgba(147, 60, 255, 0.22) 0%, rgba(52, 123, 255, 0.11) 28%, transparent 62%), radial-gradient(circle at 18% 22%, rgba(52, 123, 255, 0.14) 0%, transparent 48%), radial-gradient(circle at 84% 78%, rgba(53, 223, 255, 0.13) 0%, transparent 50%)",
        }}
      />
    </>
  );
}
