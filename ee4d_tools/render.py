import numpy as np
import pyrender
import trimesh


def create_raymond_lights():
    thetas = np.pi * np.array([1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0])
    phis = np.pi * np.array([0.0, 2.0 / 3.0, 4.0 / 3.0])
    nodes = []
    for phi, theta in zip(phis, thetas):
        xp = np.sin(theta) * np.cos(phi)
        yp = np.sin(theta) * np.sin(phi)
        zp = np.cos(theta)
        z = np.array([xp, yp, zp])
        z = z / np.linalg.norm(z)
        x = np.array([-z[1], z[0], 0.0])
        if np.linalg.norm(x) == 0:
            x = np.array([1.0, 0.0, 0.0])
        x = x / np.linalg.norm(x)
        y = np.cross(z, x)
        matrix = np.eye(4)
        matrix[:3, :3] = np.c_[x, y, z]
        light = pyrender.DirectionalLight(color=np.ones(3), intensity=1.0)
        nodes.append(pyrender.Node(light=light, matrix=matrix))
    return nodes


class Renderer:
    def hack_transform_to_camera_frame(self, vertices, camera_extrinsics):
        vertices = np.concatenate([vertices, np.ones((vertices.shape[0], 1))], axis=1)
        vertices = camera_extrinsics @ vertices.T
        vertices = vertices[:3, :].T
        vertices[..., 1:] *= -1
        return vertices, np.eye(4)

    def image_render(
        self,
        vertices,
        faces,
        image,
        camera_intrinsics,
        camera_extrinsics,
        mesh_base_color=(1.0, 1.0, 0.9),
        scene_bg_color=(0, 0, 0),
        alpha=0.75,
    ):
        if image.dtype != np.uint8:
            raise TypeError("Image should be a numpy array of type uint8")
        if camera_extrinsics.shape[0] == 3:
            camera_extrinsics = np.concatenate([camera_extrinsics, np.array([[0, 0, 0, 1]])], axis=0)

        renderer = pyrender.OffscreenRenderer(viewport_width=image.shape[1], viewport_height=image.shape[0])
        scene = pyrender.Scene(bg_color=[*scene_bg_color, 0.0], ambient_light=(0.3, 0.3, 0.3))

        vertices, camera_extrinsics = self.hack_transform_to_camera_frame(vertices, camera_extrinsics)
        vertex_colors = np.array([(*mesh_base_color, 1.0)] * vertices.shape[0])
        mesh = trimesh.Trimesh(vertices, faces.copy(), vertex_colors=vertex_colors)
        scene.add(pyrender.Mesh.from_trimesh(mesh), "mesh")

        camera = pyrender.IntrinsicsCamera(
            fx=camera_intrinsics[0, 0],
            fy=camera_intrinsics[1, 1],
            cx=camera_intrinsics[0, 2],
            cy=camera_intrinsics[1, 2],
            zfar=1e12,
        )
        scene.add_node(pyrender.Node(camera=camera, matrix=camera_extrinsics))

        for node in create_raymond_lights():
            scene.add_node(node)

        color, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
        renderer.delete()

        color = color.astype(np.float32) / 255.0
        image = image.astype(np.float32) / 255.0
        alpha_map = color[:, :, 3:] * alpha
        image = image[:, :, :3] * (1 - alpha_map) + color[:, :, :3] * alpha_map
        return (image * 255).astype(np.uint8)

