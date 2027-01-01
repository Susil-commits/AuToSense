import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center gap-1.5 rounded border px-2 py-0.5 text-[11px] font-mono font-medium uppercase tracking-wider transition-colors",
  {
    variants: {
      variant: {
        default: "border-border bg-surface-elevated text-foreground",
        healthy:
          "border-status-healthy/40 bg-status-healthy/10 text-status-healthy",
        warning:
          "border-status-warning/40 bg-status-warning/10 text-status-warning",
        critical:
          "border-status-critical/40 bg-status-critical/10 text-status-critical",
        unscored:
          "border-border bg-surface-elevated text-status-unscored",
      },
    },
    defaultVariants: {
      variant: "default",
    },
  }
);

export interface BadgeProps
  extends React.HTMLAttributes<HTMLSpanElement>,
    VariantProps<typeof badgeVariants> {}

export function Badge({ className, variant, ...props }: BadgeProps) {
  return (
    <span className={cn(badgeVariants({ variant }), className)} {...props} />
  );
}
