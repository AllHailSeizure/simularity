"""Qt inspector formatting and shared headless projection conversion."""

from simularity.viewer.display import projection_rgb8


def format_inspection(inspection) -> str:
    """Format a :class:`~simularity.viewer.inspector.PixelInspection` report."""
    lines = [
        f"pixel: ({inspection.column}, {inspection.row})",
        f"pinhole: ({inspection.pinhole_x:.6g}, {inspection.pinhole_y:.6g})",
        f"ray_class: {inspection.ray_class}",
        f"verification: {inspection.verification}",
        f"r_min: {inspection.r_min}",
        f"delta_phi: {inspection.delta_phi}",
        f"winding_turns: {inspection.winding_turns}",
        f"delta_t: {inspection.delta_t}",
        f"g: {inspection.g}",
        f"theta: {inspection.theta}",
        f"phi: {inspection.phi}",
        f"hit: {inspection.hit}",
        f"hit_r: {inspection.hit_r}",
        f"hit_phi: {inspection.hit_phi}",
        f"order: {inspection.order}",
        f"mu_em: {inspection.mu_em}",
        f"g_inf: {inspection.g_inf}",
        f"null_residual: {inspection.null_residual}",
        f"energy_drift: {inspection.energy_drift}",
        f"angular_momentum_drift: {inspection.angular_momentum_drift}",
    ]
    return "\n".join(lines)
