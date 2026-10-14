import { Atom } from "lucide-react";
import type { EnvironmentConfig, EnvironmentSnapshot, TrailPoint } from "./types";

export function ArenaView({
  snapshot,
  trail,
  config,
}: {
  snapshot: EnvironmentSnapshot | null;
  trail: TrailPoint[];
  config: EnvironmentConfig;
}) {
  const arena = snapshot?.arena ?? { width: config.arena_width, height: config.arena_height };
  const worldToView = (x: number, y: number) => ({
    x: 38 + (x / arena.width) * 924,
    y: 680 - (y / arena.height) * 640,
  });
  const agent = snapshot ? worldToView(snapshot.agent.x, snapshot.agent.y) : { x: 500, y: 360 };
  const fruit = snapshot ? worldToView(snapshot.fruit.x, snapshot.fruit.y) : { x: 760, y: 180 };
  const radiusScale = Math.min(924 / arena.width, 640 / arena.height);
  const fruitRadius = Math.max(8, (snapshot?.fruit.radius ?? config.fruit_radius) * radiusScale);
  const poison = snapshot?.poison ? worldToView(snapshot.poison.x, snapshot.poison.y) : null;
  const heatRadius = Math.min(430, Math.max(80, 260 / Math.max(0.2, config.odor_decay)));
  const sensorLeft = snapshot?.sensors
    ? worldToView(snapshot.sensors.left_position[0], snapshot.sensors.left_position[1])
    : null;
  const sensorRight = snapshot?.sensors
    ? worldToView(snapshot.sensors.right_position[0], snapshot.sensors.right_position[1])
    : null;
  const trailPoints = trail.map((point) => {
    const converted = worldToView(point.x, point.y);
    return `${converted.x},${converted.y}`;
  }).join(" ");
  const headingDegrees = snapshot ? -(snapshot.agent.heading * 180) / Math.PI : 0;

  return (
    <div className="arena-wrap">
      <svg className="arena-svg" viewBox="0 0 1000 720" role="img" aria-label="Live navigation arena">
        <defs>
          <radialGradient id="odorBloom">
            <stop offset="0%" stopColor="#ffcf66" stopOpacity="0.43" />
            <stop offset="36%" stopColor="#e88069" stopOpacity="0.18" />
            <stop offset="100%" stopColor="#71d9d4" stopOpacity="0" />
          </radialGradient>
          <radialGradient id="targetCore">
            <stop offset="0%" stopColor="#fff1c9" />
            <stop offset="35%" stopColor="#ffb45c" />
            <stop offset="100%" stopColor="#ff596c" />
          </radialGradient>
          <filter id="agentGlow" x="-80%" y="-80%" width="260%" height="260%">
            <feGaussianBlur stdDeviation="8" result="blur" />
            <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>
          </filter>
          <radialGradient id="poisonBloom">
            <stop offset="0%" stopColor="#b48cff" stopOpacity="0.36" />
            <stop offset="100%" stopColor="#b48cff" stopOpacity="0" />
          </radialGradient>
          <clipPath id="arenaClip"><rect x="38" y="40" width="924" height="640" rx="18" /></clipPath>
        </defs>
        <rect x="38" y="40" width="924" height="640" rx="18" className="arena-floor" />
        <g clipPath="url(#arenaClip)">
          {config.odor_enabled && <circle cx={fruit.x} cy={fruit.y} r={heatRadius} fill="url(#odorBloom)" />}
          {config.odor_enabled && poison && <circle cx={poison.x} cy={poison.y} r={heatRadius} fill="url(#poisonBloom)" />}
          {Array.from({ length: 11 }, (_, index) => (
            <line key={`v${index}`} x1={38 + index * 92.4} y1="40" x2={38 + index * 92.4} y2="680" className="grid-line" />
          ))}
          {Array.from({ length: 9 }, (_, index) => (
            <line key={`h${index}`} x1="38" y1={40 + index * 80} x2="962" y2={40 + index * 80} className="grid-line" />
          ))}
          {trailPoints && <polyline points={trailPoints} className="trail-line" />}
          <circle cx={fruit.x} cy={fruit.y} r={fruitRadius * 2.2} className="target-pulse" />
          <circle cx={fruit.x} cy={fruit.y} r={fruitRadius} fill="url(#targetCore)" className="target-core" />
          <line x1={fruit.x - 10} y1={fruit.y} x2={fruit.x + 10} y2={fruit.y} className="target-cross" />
          <line x1={fruit.x} y1={fruit.y - 10} x2={fruit.x} y2={fruit.y + 10} className="target-cross" />
          {poison && (
            <g className="poison-glyph" aria-label="Poison source">
              <circle cx={poison.x} cy={poison.y} r={fruitRadius} />
              <line x1={poison.x - 8} y1={poison.y - 8} x2={poison.x + 8} y2={poison.y + 8} />
              <line x1={poison.x - 8} y1={poison.y + 8} x2={poison.x + 8} y2={poison.y - 8} />
            </g>
          )}
          {sensorLeft && sensorRight && (
            <g className="sensors">
              <line x1={agent.x} y1={agent.y} x2={sensorLeft.x} y2={sensorLeft.y} />
              <line x1={agent.x} y1={agent.y} x2={sensorRight.x} y2={sensorRight.y} />
              <circle cx={sensorLeft.x} cy={sensorLeft.y} r="5" className="sensor-left" />
              <circle cx={sensorRight.x} cy={sensorRight.y} r="5" className="sensor-right" />
            </g>
          )}
          <g transform={`translate(${agent.x} ${agent.y}) rotate(${headingDegrees})`} className="agent-glyph">
            <circle r="25" className="agent-aura" />
            <path d="M 24 0 L -15 -14 L -8 0 L -15 14 Z" filter="url(#agentGlow)" />
            <circle cx="1" cy="0" r="4" />
            <line x1="24" y1="0" x2="38" y2="0" />
          </g>
        </g>
        <rect x="38" y="40" width="924" height="640" rx="18" className="arena-border" />
        <text x="55" y="66" className="axis-label">N</text>
        <text x="55" y="662" className="axis-label">0,0</text>
        <text x="945" y="662" textAnchor="end" className="axis-label">{arena.width} × {arena.height} units</text>
      </svg>
      {!snapshot && <div className="arena-loading"><Atom size={22} /> Initializing environment</div>}
    </div>
  );
}
