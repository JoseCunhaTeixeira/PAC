type IconProps = { size?: number };

const base = {
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 2,
  strokeLinecap: "round" as const,
  strokeLinejoin: "round" as const,
};

/** The hand tool: a drag moves the view. Its drawing centred in its square. */
export function HandIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M7.9 11V5.5a1.5 1.5 0 0 1 3 0V10" />
      <path d="M10.9 9.5V4a1.5 1.5 0 0 1 3 0v6" />
      <path d="M13.9 9.5V5a1.5 1.5 0 0 1 3 0v6" />
      <path d="M16.9 10.5V8a1.5 1.5 0 0 1 3 0v6a7 7 0 0 1-7 7h-1.2a6 6 0 0 1-4.6-2.2L4.4 15.3a1.5 1.5 0 0 1 2.3-1.9L7.9 15" />
    </svg>
  );
}

export function HomeIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M3 11.5 12 4l9 7.5" />
      <path d="M5 10v10h14V10" />
    </svg>
  );
}

// The three ways a line is recorded, one family: the ground, and on it a source and its fronts.
/** Active: a shot, its fronts spreading. */
export function ActiveIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M2 21H22" />
      <polygon points="7,7.8 8.38,11.11 11.95,11.39 9.23,13.72 10.06,17.21 7,15.34 3.94,17.21 4.77,13.72 2.05,11.39 5.62,11.11" />
      <path d="M12.54 5.91A9 9 0 0 1 12.54 20.09" />
      <path d="M16.71 3.62A13.5 13.5 0 0 1 18.19 20.55" />
    </svg>
  );
}

/** Passive: a receiver, fronts arriving from either side. */
export function PassiveIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M2 21H22" />
      <path d="M8.4 13H15.6L12 18.4Z" />
      <path d="M4.66 13.94A7.5 7.5 0 0 1 8.48 8.88" />
      <path d="M15.52 8.88A7.5 7.5 0 0 1 19.34 13.94" />
      <path d="M1.19 11.57A11.5 11.5 0 0 1 5.57 5.97" />
      <path d="M18.43 5.97A11.5 11.5 0 0 1 22.81 11.57" />
    </svg>
  );
}

/** Passive-active: a receiver turned source (the shots correlated like noise), its fronts. */
export function PassiveActiveIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M2 21H22" />
      <path d="M2.9 13H10.1L6.5 18.4Z" />
      <path d="M10.75 7.64A8.5 8.5 0 0 1 12.51 21.01" />
      <path d="M14.86 5.04A13 13 0 0 1 18.03 21" />
    </svg>
  );
}

/** Petrophysics: a rock outcrop, its strata. */
export function OutcropIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M2 21L9 5L13.5 13L16.5 9L22 21Z" />
      <path d="M5.2 13.8L12.2 15.2L14.6 14.4L19.4 15.4" />
      <path d="M3.6 17.6L20.6 18" />
    </svg>
  );
}

export function LayersIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <polygon points="12 2 2 7 12 12 22 7 12 2" />
      <polyline points="2 17 12 22 22 17" />
      <polyline points="2 12 12 17 22 12" />
    </svg>
  );
}

export function CrosshairIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <circle cx="12" cy="12" r="10" />
      <line x1="22" y1="12" x2="18" y2="12" />
      <line x1="6" y1="12" x2="2" y2="12" />
      <line x1="12" y1="6" x2="12" y2="2" />
      <line x1="12" y1="22" x2="12" y2="18" />
    </svg>
  );
}

export function DepthIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <line x1="3" y1="4" x2="21" y2="4" />
      <line x1="3" y1="11" x2="21" y2="11" />
      <line x1="3" y1="18" x2="21" y2="18" />
      <path d="M9 4v14" />
      <polyline points="6 15 9 18 12 15" />
    </svg>
  );
}

export function EyeIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7-10-7-10-7Z" />
      <circle cx="12" cy="12" r="3" />
    </svg>
  );
}

export function SunIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <circle cx="12" cy="12" r="5" />
      <line x1="12" y1="1" x2="12" y2="3" />
      <line x1="12" y1="21" x2="12" y2="23" />
      <line x1="4.22" y1="4.22" x2="5.64" y2="5.64" />
      <line x1="18.36" y1="18.36" x2="19.78" y2="19.78" />
      <line x1="1" y1="12" x2="3" y2="12" />
      <line x1="21" y1="12" x2="23" y2="12" />
      <line x1="4.22" y1="19.78" x2="5.64" y2="18.36" />
      <line x1="18.36" y1="5.64" x2="19.78" y2="4.22" />
    </svg>
  );
}

export function MoonIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
    </svg>
  );
}

/** The sidebar's button: a window, its left column the sidebar. */
export function SidebarIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <rect x="3" y="4" width="18" height="16" rx="2" />
      <path d="M9 4v16" />
    </svg>
  );
}

export function SendIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M12 19V5" />
      <path d="m5 12 7-7 7 7" />
    </svg>
  );
}

export function CheckIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="m5 12.5 4.5 4.5L19 7.5" />
    </svg>
  );
}

export function CrossIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M6 6l12 12M18 6 6 18" />
    </svg>
  );
}

export function ChevronIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="m9 6 6 6-6 6" />
    </svg>
  );
}

export function PlusIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M12 5v14M5 12h14" />
    </svg>
  );
}

export function SparklesIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M12 3.5 13.9 9l5.6 1.9-5.6 1.9L12 18.5l-1.9-5.7L4.5 11l5.6-2L12 3.5z" />
      <path d="M19 3v4M17 5h4" />
      <path d="M5 17v3M3.5 18.5h3" />
    </svg>
  );
}

export function FolderIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M3 7a2 2 0 0 1 2-2h4l2 2.5h8a2 2 0 0 1 2 2V17a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7z" />
    </svg>
  );
}

export function PlayIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M7 4.5v15l12.5-7.5L7 4.5z" fill="currentColor" stroke="none" />
    </svg>
  );
}

export function PauseIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <rect x="6" y="5" width="4" height="14" rx="1" fill="currentColor" stroke="none" />
      <rect x="14" y="5" width="4" height="14" rx="1" fill="currentColor" stroke="none" />
    </svg>
  );
}

/** A run's mesh: its elements, a grid of triangles. */
export function MeshIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M4 5h16v14H4z" />
      <path d="M4 12h16M12 5v14M4 5l8 7 8-7M4 19l8-7 8 7" />
    </svg>
  );
}

/** A shot's waves: fronts spreading from it. */
export function WavesIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M8.5 9.5a5 5 0 0 0 0 7M15.5 9.5a5 5 0 0 1 0 7" />
      <path d="M5.5 6.5a9 9 0 0 0 0 13M18.5 6.5a9 9 0 0 1 0 13" />
      <circle cx="12" cy="13" r="1.6" fill="currentColor" stroke="none" />
    </svg>
  );
}

export function StopIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <rect
        x="6"
        y="6"
        width="12"
        height="12"
        rx="2"
        fill="currentColor"
        stroke="none"
      />
    </svg>
  );
}

export function InfoIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <circle cx="12" cy="12" r="9.5" />
      <path d="M12 11v6" />
      <circle cx="12" cy="7.6" r="0.6" fill="currentColor" />
    </svg>
  );
}

export function AlertCircleIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <circle cx="12" cy="12" r="9.5" />
      <path d="M12 7v6" />
      <circle cx="12" cy="16.4" r="0.6" fill="currentColor" />
    </svg>
  );
}

export function AlertIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M10.3 3.9 2.4 18a2 2 0 0 0 1.7 3h15.8a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z" />
      <path d="M12 9v4.5" />
      <circle cx="12" cy="17.2" r="0.6" fill="currentColor" />
    </svg>
  );
}

export function ArrowRightIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M5 12h14M13 6l6 6-6 6" />
    </svg>
  );
}

export function ArrowLeftIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M19 12H5M11 6l-6 6 6 6" />
    </svg>
  );
}

export function ArrowUpIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M12 19V5M6 11l6-6 6 6" />
    </svg>
  );
}

export function ArrowDownIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M12 5v14M18 13l-6 6-6-6" />
    </svg>
  );
}

export function GithubIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M9 19c-4.3 1.4-4.3-2.5-6-3m12 5v-3.5c0-1 .1-1.4-.5-2 2.8-.3 5.5-1.4 5.5-6a4.6 4.6 0 0 0-1.3-3.2 4.2 4.2 0 0 0-.1-3.2s-1.1-.3-3.5 1.3a12.3 12.3 0 0 0-6.2 0C6.5 2.8 5.4 3.1 5.4 3.1a4.2 4.2 0 0 0-.1 3.2A4.6 4.6 0 0 0 4 9.5c0 4.6 2.7 5.7 5.5 6-.6.6-.6 1.2-.5 2V21" />
    </svg>
  );
}

export function BookIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H20v15H6.5A2.5 2.5 0 0 0 4 20.5v-15z" />
      <path d="M4 20.5A2.5 2.5 0 0 1 6.5 18H20v3H6.5A2.5 2.5 0 0 1 4 20.5z" />
    </svg>
  );
}

export function CpuIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <rect x="6" y="6" width="12" height="12" rx="2" />
      <rect x="9.5" y="9.5" width="5" height="5" rx="0.8" />
      <path d="M9 2.5V6M15 2.5V6M9 18v3.5M15 18v3.5M2.5 9H6M2.5 15H6M18 9h3.5M18 15h3.5" />
    </svg>
  );
}

export function SlidersIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0" />
      <circle cx="16" cy="6" r="2" />
      <circle cx="10" cy="12" r="2" />
      <circle cx="18" cy="18" r="2" />
    </svg>
  );
}

export function FilterIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M3 17c2.5 0 3-10 6-10s3.5 10 6 10 3.5-5 6-5" />
      <path d="M3 21h18" />
    </svg>
  );
}

export function ClockIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <circle cx="12" cy="12" r="9.5" />
      <path d="M12 7v5l3.5 2" />
    </svg>
  );
}

export function ScissorsIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <circle cx="6" cy="6.5" r="2.5" />
      <circle cx="6" cy="17.5" r="2.5" />
      <path d="M8.2 8 20 18M8.2 16 20 6" />
    </svg>
  );
}

export function PulseIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M2 12h4l2.5-6 4 13 3-9 1.5 2H22" />
    </svg>
  );
}

export function StackIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M3 7c2-2.5 4-2.5 6 0s4 2.5 6 0 4-2.5 6 0" />
      <path d="M3 12c2-2.5 4-2.5 6 0s4 2.5 6 0 4-2.5 6 0" />
      <path d="M3 18.5h18" strokeWidth={2.6} />
    </svg>
  );
}

export function ImageIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <rect x="3" y="3" width="18" height="18" rx="2.5" />
      <path d="M6.5 17.5c2-5.5 5-9 11-10.5" />
    </svg>
  );
}

export function SpectrumIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M3 3v18h18" />
      <path d="M6.5 17c1.5-5 3.5-9 7-10.5S19 6 20.5 5" />
      <path d="M6.5 17c2-3 4.5-5 8-5.5" opacity={0.55} />
    </svg>
  );
}

export function RulerIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <rect x="2.5" y="8" width="19" height="8" rx="1.5" />
      <path d="M6.5 8v3M10.5 8v4M14.5 8v3M18.5 8v4" />
    </svg>
  );
}

export function TrashIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M4 7h16M9.5 7V4.5h5V7M6.5 7l1 13h9l1-13" />
    </svg>
  );
}

export function LassoIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <ellipse cx="12" cy="9.5" rx="8.5" ry="5.5" strokeDasharray="3 2.4" />
      <path d="M7 14.5c-1 2 .5 3.5 2 3s1.5 3 -.5 4" />
    </svg>
  );
}

export function ZoomIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <circle cx="10.5" cy="10.5" r="6.5" />
      <path d="m20 20-4.8-4.8M8 10.5h5M10.5 8v5" />
    </svg>
  );
}

export function PencilIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z" />
      <path d="m14.5 5.5 3 3" />
    </svg>
  );
}

export function StrataIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <path d="M2.5 7.5c3-1.5 6 1.5 9.5 0s6.5-1.5 9.5 0" />
      <path d="M2.5 12.5c3-1.5 6 1.5 9.5 0s6.5-1.5 9.5 0" />
      <path d="M2.5 17.5c3-1.5 6 1.5 9.5 0s6.5-1.5 9.5 0" />
    </svg>
  );
}

export function GripIcon({ size = 18 }: IconProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="currentColor"
      stroke="none"
    >
      <circle cx="9" cy="6" r="1.5" />
      <circle cx="15" cy="6" r="1.5" />
      <circle cx="9" cy="12" r="1.5" />
      <circle cx="15" cy="12" r="1.5" />
      <circle cx="9" cy="18" r="1.5" />
      <circle cx="15" cy="18" r="1.5" />
    </svg>
  );
}

export function CopyIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <rect x="9" y="9" width="12" height="12" rx="2" />
      <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
    </svg>
  );
}

export function LockIcon({ size = 18 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" {...base}>
      <rect x="5" y="11" width="14" height="10" rx="2" />
      <path d="M8 11V8a4 4 0 0 1 8 0v3" />
    </svg>
  );
}

// The Drawing page's drawing tools, on a 20 px square, their strokes as fine as the icons'
// above at their size.
const tool = { ...base, strokeWidth: 1.5 };

/** Select and move: the pointer, its drawing centred in its square. */
export function SelectIcon({ size = 20 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" {...tool}>
      <path d="M5 2.5v13l3.5-3.5L11 17.5l2-1-2.5-5.5H15z" fill="currentColor" stroke="none" />
    </svg>
  );
}

/** A point added to a curve. */
export function AddPointIcon({ size = 20 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" {...tool}>
      <path d="M2 14c4-6 8-6 16-4" />
      <circle cx="10" cy="10.4" r="2.4" fill="currentColor" />
      <path d="M15 2v5M12.5 4.5h5" />
    </svg>
  );
}

/** A layer: its base drawn across, the next one under. */
export function InterfaceIcon({ size = 20 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" {...tool}>
      <path d="M2 9c3-3 6 2 9-1s5-1 7 0" />
      <path d="M2 14c3-2 7 1 10-1s4-1 6 0" opacity=".45" />
    </svg>
  );
}

/** A body: its outline, point by point. */
export function OutlineIcon({ size = 20 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" {...tool}>
      <path d="M4 8l5-5 7 3-1 8-8 3z" />
      {[
        [4, 8],
        [9, 3],
        [16, 6],
        [15, 14],
        [7, 17],
      ].map(([x, y]) => (
        <circle key={x} cx={x} cy={y} r="1.6" fill="currentColor" stroke="none" />
      ))}
    </svg>
  );
}

export function CircleIcon({ size = 20 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" {...tool}>
      <circle cx="10" cy="10" r="6.5" />
    </svg>
  );
}

export function EllipseIcon({ size = 20 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" {...tool}>
      <ellipse cx="10" cy="10" rx="8" ry="5" />
    </svg>
  );
}

export function RectangleIcon({ size = 20 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" {...tool}>
      <rect x="3" y="5" width="14" height="10" rx="0.5" />
    </svg>
  );
}

/** The ground's surface: its line over the ground. */
export function SurfaceIcon({ size = 20 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" {...tool}>
      <path d="M2 12.5c2.5-6 5-7 8-3.5s5.5 3 8-1.5" />
      <path d="M4.5 15.5v2M8.5 14.5v3M12.5 14v3.5M16.5 12.5v5" opacity=".45" />
    </svg>
  );
}

/** The water table: its dashed line and its ▽. */
export function WaterTableIcon({ size = 20 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" {...tool}>
      <path d="M2 15h3.5M8.5 15h3M14.5 15H18" />
      <path d="M5.5 4.5h9L10 12.5z" fill="currentColor" stroke="none" />
    </svg>
  );
}

/** The receivers: ▽ on the line. */
export function ReceiversIcon({ size = 20 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" {...tool}>
      <path d="M1.5 15h17" />
      <path d="M4 7h4l-2 6zM12 7h4l-2 6z" fill="currentColor" />
    </svg>
  );
}

/** The shots: a ★ over the line. */
export function ShotsIcon({ size = 20 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" {...tool}>
      <path d="M1.5 17h17" />
      <path d="M10 2.5l1.8 3.7 4 .6-2.9 2.8.7 4-3.6-1.9-3.6 1.9.7-4-2.9-2.8 4-.6z" fill="currentColor" stroke="none" />
    </svg>
  );
}

/** Curves drawn smooth. */
export function SmoothIcon({ size = 20 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" {...tool}>
      <path d="M2 14c4 0 4-8 8-8s4 8 8 8" />
    </svg>
  );
}

/** Curves drawn straight between their points. */
export function StraightIcon({ size = 20 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" {...tool}>
      <path d="M2 14l5-8h6l5 8" />
    </svg>
  );
}

/** Points snapped to the grid's cells. */
export function SnapIcon({ size = 20 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" {...tool}>
      {[4, 10, 16].map((x) =>
        [4, 10, 16].map((y) => <circle key={`${x}${y}`} cx={x} cy={y} r="1.3" fill="currentColor" stroke="none" />),
      )}
      <path d="M4 16l6-6" />
    </svg>
  );
}

export function UndoIcon({ size = 20 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" {...tool}>
      <path d="M7 5L3 9l4 4M3 9h9a5 5 0 010 10h-2" />
    </svg>
  );
}

export function RedoIcon({ size = 20 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" {...tool}>
      <path d="M13 5l4 4-4 4M17 9H8a5 5 0 000 10h2" />
    </svg>
  );
}

/** The view fitted to the section. */
export function FitIcon({ size = 20 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" {...tool}>
      <path d="M3 7V3h4M13 3h4v4M17 13v4h-4M7 17H3v-4" />
    </svg>
  );
}
