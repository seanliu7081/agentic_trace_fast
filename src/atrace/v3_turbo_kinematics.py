"""Batched float64 forward kinematics for repeated TRACE IK and arm certificates."""
import numpy as np
from numba import njit


@njit(cache=True)
def _forward(q, root_R, root_p, parent, local_R, local_p, joints, axes, pivots, skew, skew2):
    n, bodies = len(q), len(parent)
    rotations = np.empty((n, bodies, 3, 3))
    positions = np.empty((n, bodies, 3))
    local = np.empty((3, 3))
    before = np.empty((3, 3))
    for config in range(n):
        for body in range(bodies):
            R, p = rotations[config, body], positions[config, body]
            ancestor = parent[body]
            if ancestor < 0:
                R[:] = root_R
                p[:] = root_p
            else:
                Rp = rotations[config, ancestor]
                for i in range(3):
                    p[i] = positions[config, ancestor, i] + np.dot(Rp[i], local_p[body])
                    for j in range(3):
                        R[i, j] = (Rp[i, 0] * local_R[body, 0, j] + Rp[i, 1] * local_R[body, 1, j]
                                   + Rp[i, 2] * local_R[body, 2, j])
            joint, kind = joints[body]
            if joint < 0:
                continue
            value = q[config, joint]
            if kind == 1:  # revolute: Rodrigues about the joint pivot in body coordinates
                sine, versine = np.sin(value), 1.0 - np.cos(value)
                before[:] = R
                for i in range(3):
                    for j in range(3):
                        local[i, j] = (i == j) + sine * skew[body, i, j] + versine * skew2[body, i, j]
                for i in range(3):
                    for j in range(3):
                        R[i, j] = (before[i, 0] * local[0, j] + before[i, 1] * local[1, j]
                                   + before[i, 2] * local[2, j])
                    p[i] += np.dot(before[i], pivots[body]) - np.dot(R[i], pivots[body])
            else:  # prismatic
                for i in range(3):
                    p[i] += np.dot(R[i], axes[body]) * value
    return rotations, positions


@njit(cache=True)
def _jacobian(R, p, site_body, site_offset, arm, axes, pivots):
    jac = np.empty((len(R), 6, 7))
    for config in range(len(R)):
        site = p[config, site_body] + R[config, site_body] @ site_offset
        for i, body in enumerate(arm):
            axis = R[config, body] @ axes[body]
            rel = site - (p[config, body] + R[config, body] @ pivots[body])
            jac[config, 0, i] = axis[1] * rel[2] - axis[2] * rel[1]
            jac[config, 1, i] = axis[2] * rel[0] - axis[0] * rel[2]
            jac[config, 2, i] = axis[0] * rel[1] - axis[1] * rel[0]
            jac[config, 3:, i] = axis
    return jac


def kinematic_arrays(robot):
    """Pack the episode robot's joint descriptions for the Numba kinematics kernels."""
    import mujoco
    bodies = len(robot.parent)
    joints = np.full((bodies, 2), -1, dtype=np.int64)
    axes, pivots = np.zeros((bodies, 3)), np.zeros((bodies, 3))
    skew = np.zeros((bodies, 3, 3))
    for i, joint in enumerate(robot.joint_of_body):
        if joint is None:
            continue
        kind, axis, pivot, index = joint
        joints[i] = [index, int(kind == mujoco.mjtJoint.mjJNT_HINGE)]
        axes[i], pivots[i] = axis, pivot
        x, y, z = axis
        skew[i] = [[0, -z, y], [z, 0, -x], [-y, x, 0]]
    return (robot.root_R, robot.root_p, robot.parent, robot.local_R, robot.local_p,
            joints, axes, pivots, skew, skew @ skew)


def install_kinematics(robot):
    """Use the episode's public robot geometry, including its actual hand, base and joint axes."""
    arrays = kinematic_arrays(robot)
    axes, pivots = arrays[6:8]
    arm = np.asarray(robot.arm_body_of_joint)
    def fk(q):
        q = np.atleast_2d(np.asarray(q, dtype=float))
        if q.shape[1] == 7:
            q = robot.full_q(q)
        return _forward(q, *arrays)
    def jacobian(q, R=None, P=None):
        if R is None:
            R, P = fk(q)
        return _jacobian(R, P, robot.site_body, robot.site_p, arm, axes, pivots)
    robot.fk, robot.jacobian = fk, jacobian


class CollisionSamples:
    """Transform only the requested samples, preserving their concatenated body order."""

    def __init__(self, points):
        self.points = points
        self.selections = {}

    def __call__(self, rotations, positions, groups=None):
        key = None if groups is None else tuple(groups)
        if key not in self.selections:
            offset = count = 0
            links = []
            for body, local in enumerate(self.points.local):
                end = offset + len(local)
                if key is not None:
                    local = local[np.isin(self.points.group[offset:end], key)]
                if len(local):
                    links.append((body, local, slice(count, count + len(local))))
                    count += len(local)
                offset = end
            self.selections[key] = links, count
        links, count = self.selections[key]
        world = np.empty((len(rotations), count, 3), dtype=rotations.dtype)
        for body, local, dest in links:
            # Same three-product contraction as RobotModel.points_world. The sample
            # dimension is contiguous during evaluation of each output coordinate.
            coords = np.einsum("nij,kj->nik", rotations[:, body], local)
            coords += positions[:, body, :, None]
            world[:, dest] = coords.transpose(0, 2, 1)
        return world
