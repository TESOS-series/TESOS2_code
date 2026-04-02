"""
Module Name: analysis_dendrite
Affiliation: CIBR_CDSC
Author: Yao, Jingyi

Description:
    Dendrite-centric geometry: branch parsing, 3D Sholl analysis, intersections with spheres, projected
    areas, mesh distances (vedo), and feature export for morphology studies.

Functions:
    - load_neuron_swc, get_crossing_points_3d, sholl_analysis_3d: Branch and Sholl utilities.
    - point_to_mesh_distance, swc_to_projected_area_on_plane, arbor_analysis: Metrics and projections.
    - geometry_plotting, sholl_plotting, save_features: Visualization and feature I/O.

Usage:
    Configure paths in plotting sections or import functions for custom dendrite QC pipelines.

Copyright:
    Copyright (c) Jingyi Yao / CIBR_CDSC.

Note:
    If this code is used in academic publication,
    please cite or acknowledge the author.
"""

import math
import os

import numpy as np
import pandas as pd
import vedo
from scipy.spatial import ConvexHull, distance_matrix
from vedo import (Cone, Line, Mesh, Plane, Plotter, Points, Sphere, Text2D,
                  merge)

from swc_processing import read_swc


def load_neuron_swc(swc_df):
    """
    Build branch segments from SWC DataFrame rows.

    Returns
    -------
    list of ((x,y,z), (x,y,z))
        Undirected segments from parent to child nodes.
    """

    neuron_points = {int(row['n']): (row['x'], row['y'], row['z']) for _, row in swc_df.iterrows()}

    branches = []
    for _, row in swc_df.iterrows():
        current_id = int(row['n'])
        parent_id = int(row['parent'])
        if parent_id != -1 and parent_id in neuron_points:
            branches.append((neuron_points[parent_id], neuron_points[current_id]))

    return branches

def get_crossing_points_3d(branches, center, radius):
    """
    Intersection points of branch segments with a sphere of given radius around center.
    """
    crossing_points = []
    for p1, p2 in branches:
        d1 = np.linalg.norm(np.array(p1) - np.array(center))
        d2 = np.linalg.norm(np.array(p2) - np.array(center))
        
        if (d1 - radius) * (d2 - radius) < 0:
            t = (radius - d1) / (d2 - d1)
            crossing_point = (1 - t) * np.array(p1) + t * np.array(p2)
            crossing_points.append(crossing_point)
                
    return crossing_points

def sholl_analysis_3d(neuron_df, center, max_radius, radius_step):
    """
    3D Sholl analysis: crossings per concentric shell and branch list.

    Returns
    -------
    all_crossing_points : list
    radius_cross_counts : dict
    branches : list
    """
    branches = load_neuron_swc(neuron_df)

    all_crossing_points = []
    radius_cross_counts = {}
    
    radii = np.arange(radius_step, max_radius + radius_step, radius_step)
    for radius in radii:
        crossing_points = get_crossing_points_3d(branches, center, radius)
        cross_count = len(crossing_points)

        all_crossing_points.extend(crossing_points)
        
        radius_cross_counts[radius] = cross_count

    return all_crossing_points, radius_cross_counts, branches


def point_to_mesh_distance(point, mesh):
    """
    Calculate the shortest perpendicular distance from a point to a vedo Mesh object and
    return the distance along with the plane equation at this distance.

    Parameters:
    ----------
    point : tuple
        Coordinates of the target point, in the format (x, y, z).

    mesh : vedo.Mesh
        Vedo Mesh object.

    Returns:
    -------
    tuple
        - distance : float
          Shortest perpendicular distance from the point to the mesh.
        - closest_point : tuple
          Coordinates of the closest point on the mesh.
        - normal_plane : tuple
          Coefficients (a, b, c, d) of the perpendicular plane equation.
    """
    closest_point = mesh.closest_point(point)
    distance = np.linalg.norm(np.array(closest_point) - np.array(point))
    distance_vector = np.array(closest_point) - np.array(point)
    distance_vector /= np.linalg.norm(distance_vector)
    a, b, c = distance_vector
    d = -np.dot(distance_vector, point)
    normal_plane = (a, b, c, d)
    return distance, closest_point, normal_plane

def normal_angel(normal_plane):
    """
    Calculate the angles between the normal vector of a plane and the negative y-axis in the xy-plane and zy-plane.
    Parameters:
    normal_plane (array-like): A 3-element array representing the normal vector of the plane.
    Returns:
    tuple: A tuple containing two angles in degrees:
        - angle_xy: The angle between the normal vector's projection in the xy-plane and the negative y-axis.
        - angle_zy: The angle between the normal vector's projection in the zy-plane and the negative y-axis.
    """
    
    
    # Calculate the angle between the normal_plane in the xy-plane and the negative y-axis
    xy_projection = np.array([normal_plane[0], normal_plane[1], 0])
    xy_projection /= np.linalg.norm(xy_projection)
    angle_xy = np.arccos(np.dot(xy_projection, np.array([0, -1, 0])))
    angle_xy = np.degrees(angle_xy)
    if np.cross(xy_projection, np.array([0, -1, 0]))[2] > 0:
        angle_xy = -angle_xy

    # Calculate the angle between the normal_plane in the zy-plane and the negative y-axis
    zy_projection = np.array([0, normal_plane[1], normal_plane[2]])
    zy_projection /= np.linalg.norm(zy_projection)
    angle_zy = np.arccos(np.dot(zy_projection, np.array([0, -1, 0])))
    angle_zy = np.degrees(angle_zy)
    if np.cross(zy_projection, np.array([0, -1, 0]))[0] < 0:
        angle_zy = -angle_zy
        
    return angle_xy, angle_zy

def swc_to_projected_area_on_plane(swc_points, normal_plane):
    """
    Project SWC neuron points onto a specified plane and compute the projected area.

    Parameters:
    ----------
    swc_points : list
        List of 3D coordinates of SWC points.

    normal_plane : tuple
        Plane equation coefficients (a, b, c, d).

    Returns:
    -------
    tuple
        - projected_area : float
          Area of the 2D convex hull formed by the projected points.
        - projected_points : np.array
          Projected points in 3D.
        - projected_2d_points : np.array
          Projected points in the 2D coordinate system.
        - hull : scipy.spatial.ConvexHull
          Convex hull of the projected 2D points.
    """
    a, b, c, d = normal_plane
    normal = np.array([a, b, c])
    points = np.array(swc_points)
    projected_points = points - np.outer(np.dot(points, normal) + d, normal) / np.dot(
        normal, normal
    )
    arbitrary_vector = np.array([1, 0, 0]) if normal[0] == 0 else np.array([0, 1, 0])
    x_axis = np.cross(normal, arbitrary_vector)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(normal, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    projected_2d_points = np.dot(projected_points, np.vstack([x_axis, y_axis]).T)
    hull = ConvexHull(projected_2d_points)
    projected_area = hull.area
    return projected_area, projected_points, projected_2d_points, hull


def widest_distance_through_soma(projected_points, projected_2d_points):
    """
    Calculate the widest distance passing through the soma point on the projection plane.

    Parameters:
    ----------
    projected_points : np.array
        Projected points in 3D.

    projected_2d_points : np.array
        Projected points in 2D.

    Returns:
    -------
    tuple
        - max_distance : float
          Widest distance from soma on the projection plane.
        - endpoints : list
          Coordinates of endpoints for this widest distance.
    """
    projected_soma = projected_points[0]
    projected_2d_soma = projected_2d_points[0]
    distances = np.linalg.norm(projected_2d_points - projected_2d_soma, axis=1)
    max_distance = np.max(distances)
    farthest_point = projected_points[np.argmax(distances)]
    endpoints = [projected_soma, farthest_point]
    return max_distance, endpoints


def find_farthest_distance(projected_points):
    """
    Find the farthest distance between any two points in a set of projected points.

    Parameters:
    ----------
    projected_points : np.array
        Projected points in 3D.

    Returns:
    -------
    tuple
        - max_distance : float
          Maximum distance between any two points in the projected set.
        - endpoints : list
          Coordinates of the points corresponding to the maximum distance.
    """
    dist_matrix = distance_matrix(projected_points, projected_points)
    max_index = np.unravel_index(np.argmax(dist_matrix), dist_matrix.shape)
    max_distance = dist_matrix[max_index]
    endpoints = projected_points[list(max_index)]
    return max_distance, endpoints


def find_max_projected_area(point_cloud, soma_point, direction_vector, angle_step=1):
    """
    Rotate a plane around a direction vector to find the orientation with the maximum projected area.

    Parameters:
    ----------
    point_cloud : list
        List of 3D coordinates of neuron points.

    soma_point : tuple
        Coordinates of the soma point.

    direction_vector : tuple
        Plane's normal vector components.

    angle_step : float
        Angle increment (degrees) for plane rotation. Default is 1 degree.

    Returns:
    -------
    tuple
        - best_plane_normal : np.array
          Normal vector of the plane yielding the maximum projected area.
        - best_projected_points : np.array
          Coordinates of the best projection points.
        - max_area : float
          Maximum projected area achieved.
        - best_hull : scipy.spatial.ConvexHull
          Convex hull of the projected 2D points in the optimal orientation.
        - best_angle : float
          Angle corresponding to the best projected area.
        - initial_normal : np.array
          Initial normal vector of the plane.
    """
    a, b, c, d = direction_vector
    direction_vector = np.array([a, b, c]) / np.linalg.norm([a, b, c])
    initial_normal = np.array([-b, a, 0]) if b >= 0 else np.array([b, -a, 0])
    initial_normal /= np.linalg.norm(initial_normal)

    max_area = 0
    best_plane_normal = None

    for angle in np.arange(0, 181, angle_step):
        rad = np.radians(angle)
        rotation_matrix = (
            np.cos(rad) * np.eye(3)
            + np.sin(rad) * np.cross(np.eye(3), direction_vector)
            + (1 - np.cos(rad)) * np.outer(direction_vector, direction_vector)
        )
        plane_normal = rotation_matrix @ initial_normal
        plane_normal /= np.linalg.norm(plane_normal)
        projected_points = vedo.Points(point_cloud).project_on_plane(
            plane=vedo.Plane(pos=soma_point, normal=plane_normal, s=(1000, 1000))
        )
        arbitrary_vector = (
            np.array([1, 0, 0]) if plane_normal[0] == 0 else np.array([0, 1, 0])
        )
        x_axis = np.cross(plane_normal, arbitrary_vector)
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(plane_normal, x_axis)
        y_axis /= np.linalg.norm(y_axis)
        projected_2d_points = np.dot(
            projected_points.coordinates, np.vstack([x_axis, y_axis]).T
        )
        hull = ConvexHull(projected_2d_points)
        area = hull.area
        if area > max_area:
            max_area = area
            best_plane_normal = plane_normal
            best_projected_points = projected_points.coordinates
            best_hull = hull
            best_angle = angle

    return (
        best_plane_normal,
        best_projected_points,
        max_area,
        best_hull,
        best_angle,
        initial_normal,
    )


def geometry_plotting():
    """
    Visualize the geometry analysis results for the neuron, including the soma, projections,
    hulls, and distance lines.

    Visualization Elements:
    -----------------------
    - Top mesh of SC surface and neuron points
    - Soma point, projected points, and projection plane
    - Convex hull of projected points on plane
    - Lines for minimum distance, widest distance, and farthest 3D distance
    - Text annotations for neuron name, minimum distance, projected area, widest distance, etc.

    Notes:
    -----
    This function adds multiple elements to a Vedo plotter for visualizing the spatial features
    and projections of the neuron on the SC surface.
    """
    plotter = Plotter()
    plotter += top_mesh.alpha(0.3)
    # plotter += upper_surface.alpha(0.3)
    min_3d_line = Line(soma_point, closest_point, c="pink", lw=5)
    plotter += min_3d_line

    # Draw soma, neuron points, and projected points
    soma = Points([soma_point], r=10, c="red")
    neuron_points = Points(swc_points[1:], r=5, c="blue")
    projected_pts = Points(projected_points[1:], r=5, c="green")
    plotter += soma
    plotter += neuron_points
    plotter += projected_pts

    # Draw projection plane
    projection_plane = Plane(
        pos=soma_point, normal=normal_plane[:3], s=(1000, 1000), c="gray", alpha=0.2
    )
    plotter += projection_plane

    # Draw convex hull
    hull_vertices = np.append(hull.vertices, hull.vertices[0])
    hull_points = [projected_points[i] for i in hull_vertices]
    hull_lines = [
        Line(hull_points[i], hull_points[i + 1], c="purple", lw=2)
        for i in range(len(hull_points) - 1)
    ]
    plotter += hull_lines

    # Draw widest and farthest distance lines
    max_line = Line(endpoints[0], endpoints[1], c="red", lw=3)
    farthest_line = Line(
        farthest_endpoints_3d[0], farthest_endpoints_3d[1], c="orange", lw=3
    )
    plotter += max_line
    plotter += farthest_line

    # Projected points and plane for max area
    projected_points_actor = Points(best_projected_points, c="gold", r=5)
    plotter += projected_points_actor
    vertical_plane = Plane(
        pos=soma_point,
        normal=best_plane_normal,
        s=(1000, 1000),
        c="lightblue",
        alpha=0.5,
    )
    plotter += vertical_plane

    # Draw convex hull for best angle projection
    best_hull_vertices = np.append(best_hull.vertices, best_hull.vertices[0])
    best_hull_points = [best_projected_points[i] for i in best_hull_vertices]
    best_hull_lines = [
        Line(best_hull_points[i], best_hull_points[i + 1], c="purple", lw=2)
        for i in range(len(best_hull_points) - 1)
    ]
    plotter += best_hull_lines

    # Display text information from feature_list
    y_pos = 0.99
    for key, value in feature_list.items():
        text = Text2D(f"{key}: {value}", pos=(0.01, y_pos), c="black", bg="white", s=0.8)
        plotter += text
        y_pos -= 0.03

    plotter.show(axes=True)
    plotter.close()


def segment_sphere(center, radius, normal_plane):
    """
    Segment a sphere into three parts: upper, middle, and lower regions relative to a plane.

    Parameters:
    ----------
    center : tuple
        Center of the sphere.

    radius : float
        Radius of the sphere.

    normal_plane : tuple
        Plane equation coefficients (a, b, c, d).

    Returns:
    -------
    tuple
        - upper : vedo.Mesh
          Mesh of the upper segment of the sphere.
        - lower : vedo.Mesh
          Mesh of the lower segment of the sphere.
        - middle : vedo.Mesh
          Mesh of the middle segment of the sphere.
    """
    a, b, c, d = normal_plane
    normal = np.array([a, b, c])
    sphere = Sphere(pos=center, r=radius, res=100).wireframe(False).c("lightblue")
    upper_cone = Cone(
        pos=center + (normal * radius * 0.5),
        r=radius,
        height=radius,
        axis=-normal,
        res=100,
    )
    lower_cone = Cone(
        pos=center - (normal * radius * 0.5),
        r=radius,
        height=radius,
        axis=normal,
        res=100,
    )
    upper_top, rest = sphere.clone().cut_with_mesh(upper_cone, keep=True).unpack()
    lower_top, middle_ring = rest.clone().cut_with_mesh(lower_cone, keep=True).unpack()
    upper_rest = upper_cone.clone().cut_with_plane(
        origin=center + (normal * radius * math.sqrt(2) / 2), normal=-normal
    )
    lower_rest = lower_cone.clone().cut_with_plane(
        origin=center - (normal * radius * math.sqrt(2) / 2), normal=normal
    )
    upper = merge([upper_top, upper_rest]).cap()
    lower = merge([lower_rest, lower_top]).cap()
    middle = merge([upper_rest, middle_ring, lower_rest]).cap()
    return upper, lower, middle


def arbor_analysis(soma_point, max_radius, normal_plane, all_crossing_points):
    """
    Analyze neuron arbor orientation by calculating counts of crossings in upper, lower, and middle segments.

    Parameters:
    ----------
    soma_point : tuple
        Coordinates of the soma point.

    max_radius : float
        Maximum radius for Sholl analysis.

    normal_plane : tuple
        Plane equation coefficients (a, b, c, d).

    all_crossing_points : vedo.Points
        Crossing points from Sholl analysis.

    Returns:
    -------
    tuple
        - arbor_orientation_index : float
          Index quantifying vertical vs horizontal arbor orientation.
        - vertical_arbor_orientation_index : float
          Index quantifying upper vs lower arbor orientation.
        - list : list of vedo.Mesh
          Segmented parts (upper, lower, middle) and corresponding crossing points.
    """
    upper, lower, middle = segment_sphere(soma_point, max_radius, normal_plane)
    upper_crossings = upper.inside_points(all_crossing_points)
    lower_crossings = lower.inside_points(all_crossing_points)
    horizontal_crossings = middle.inside_points(all_crossing_points)
    
    upper_count = upper_crossings.npoints
    lower_count = lower_crossings.npoints
    horizontal_count = horizontal_crossings.npoints
    
    vertical_count = upper_count + lower_count
    arbor_orientation_index = (vertical_count - horizontal_count) / len(all_crossing_points)
    vertical_arbor_orientation_index = (upper_count - lower_count) / vertical_count if vertical_count != 0 else None
    return (
        arbor_orientation_index,
        vertical_arbor_orientation_index,
        [upper, lower, middle, upper_crossings, lower_crossings, horizontal_crossings],
    )


def sholl_plotting():
    """
    Visualize Sholl analysis results, including Sholl spheres, segmented regions, and crossings.

    Visualization Elements:
    -----------------------
    - Sholl analysis spheres with different radii
    - Upper, lower, and middle segments of a sphere for arbor orientation
    - Points for upper, lower, and horizontal crossings
    - Lines representing neuron branches

    Notes:
    -----
    This function adds elements to a Vedo plotter to display Sholl analysis results for
    neuron branching, showing arbor orientation based on segment crossings.
    """
    plotter = Plotter()
    upper, lower, middle, upper_crossings, lower_crossings, horizontal_crossings = (
        for_plotting
    )
    radii = np.arange(25, max_sholl_radii, 25)

    # Draw Sholl spheres for each radius
    for radius in radii:
        sholl_sphere = Sphere(pos=soma_point, r=radius).c("gray").alpha(0.02)
        plotter += sholl_sphere

    # Draw segmented parts and crossing points
    plotter += upper.c("red").alpha(0.05)
    plotter += lower.c("green").alpha(0.05)
    plotter += middle.c("blue").alpha(0.05)
    plotter += Points(upper_crossings.coordinates, r=6).c("red")
    plotter += Points(lower_crossings.coordinates, r=6).c("green")
    plotter += Points(horizontal_crossings.coordinates, r=6).c("blue")

    # Draw neuron branches
    for p1, p2 in branches:
        branch_line = Line(p1, p2, c="white", lw=2)
        plotter += branch_line

    y_pos = 0.99
    for key, value in sholl_list.items():
        text = Text2D(f"{key}: {value}", pos=(0.01, y_pos), c="black", bg="white", s=0.8)
        plotter += text
        y_pos -= 0.03

    plotter.show(axes=True)
    plotter.close()


def save_features(feature_list, out_path):
    """
    Save neuron features to an Excel file.

    Parameters:
    ----------
    feature_list : list of dict
        List of dictionaries containing neuron features.

    out_path : str
        Path to save the output Excel file.

    Returns:
    -------
    None
    """
    feature_df = pd.DataFrame(feature_list)
    with pd.ExcelWriter(out_path) as writer:
        feature_df.to_excel(writer, index=False)


if __name__ == "__main__":

    # Input directory of annotated SWC files
    input_root  = r'D:\DATA\002_Zhaohu\analysis_results\neuron\data\swc_warp_1um_annotated'
    output_root = r"D:\DATA\002_Zhaohu\analysis_results\neuron\dendrite_analysis.xlsx"
    ############################## geometry analysis ####################################
    

    summary = []

    input_list = [f for f in os.listdir(input_root) if f.endswith('.csv')]

    # Sort SWC files based on naming convention
    def sort_key(key):
        name = key[:-4]  # strip extension
        parts = name.split('_')
        # trailing token is numeric id
        last_num = int(parts[-1])
        # remainder is sample name
        sample = "_".join(parts[:-1])
        return (sample, last_num)

    sorted_keys = sorted(input_list, key=sort_key)

    for f in sorted_keys:
        feature_list = dict.fromkeys(
            ["Neuron ID", "Soma Region"]
        )
        feature_list["Neuron ID"] = f.replace(".csv", "")
        print(f)

        # Load neuron data and select appropriate SC mesh
        swc_data = read_swc(os.path.join(input_root, f), ori_swc=False)
        soma_region = swc_data[swc_data["parent"] == -1]["region"].values[0]
        feature_list["Soma Region"] = soma_region
        if soma_region.startswith("MOs"):
            top_mesh = vedo.Mesh("path/to/MOs_top.obj")
            text = "MOs"
        elif soma_region.startswith("Secondary motor area"):
            top_mesh = vedo.Mesh("path/to/Secondary_motor_area_top.obj")
            text = "Secondary motor area"
        else:
            # print(soma_region)
            continue

        dendrite = swc_data[(swc_data["type"] == 1) | (swc_data["type"] == 3)| (swc_data["type"] == 4)]
        # dendrite point list
        swc_points = dendrite[["x", "y", "z"]].values.tolist()
        soma_point = dendrite[dendrite["parent"] == -1][
            ["x", "y", "z"]
        ].values.tolist()[0]
        # soma and normal_plane from point_to_mesh_distance
        threeD_min_distance, closest_point, normal_plane = point_to_mesh_distance(
            soma_point, top_mesh
        )
        
        angle_xy, angle_zy = normal_angel(normal_plane)

        feature_list[f"Min Distance to {text}"] = threeD_min_distance
        feature_list["Angle of Sagittal"] = angle_xy
        feature_list["Angle of Coronal"] = angle_zy
        # projected area and max width
        projected_area, projected_points, projected_2d_points, hull = (
            swc_to_projected_area_on_plane(swc_points, normal_plane)
        )
        feature_list["Projected Area"] = projected_area
        max_distance_from_soma, endpoints = widest_distance_through_soma(
            projected_points, projected_2d_points
        )
        feature_list["Widest Distance from Soma"] = max_distance_from_soma

        # max distance between two points in the plane
        widest_distance, farthest_endpoints_3d = find_farthest_distance(
            projected_points
        )
        feature_list["Widest Distance on Plane"] = widest_distance

        (
            best_plane_normal,
            best_projected_points,
            max_area,
            best_hull,
            best_angle,
            initial_normal,
        ) = find_max_projected_area(swc_points, soma_point, normal_plane)
        feature_list["Max Vertical Area"] = max_area
        feature_list["Max Vertical Angle"] = best_angle

        ##########################     Sholl Analysis    #########################
        sholl_list = {}
        radius_step = 25
        max_sholl_radii = (
            np.ceil(np.max(vedo.Points(swc_points).distance_to(vedo.Point(soma_point))))
            + radius_step
        )
        all_crossing_points, radius_cross_counts, branches = sholl_analysis_3d(
            dendrite,
            center=soma_point,
            max_radius=max_sholl_radii,
            radius_step=radius_step,
        )
        max_num_points_radius = max(radius_cross_counts, key=radius_cross_counts.get)
        max_crossings = radius_cross_counts[max_num_points_radius]

        sholl_list["Total Num of Sholl Points"] = len(all_crossing_points)
        sholl_list["Max Num of sholl points"] = max_crossings
        sholl_list["Sholl Radius of Max Num"] = max_num_points_radius

        arbor_orientation_index, vertical_arbor_orientation_index, for_plotting = (
            arbor_analysis(
                soma_point,
                max_sholl_radii,
                normal_plane,
                all_crossing_points,
            )
        )

        sholl_list["Arbor Orientation Index"] = arbor_orientation_index
        sholl_list["Vertical Arbor Orientation Index"] = (
            vertical_arbor_orientation_index
        )

        summary.append(feature_list | sholl_list)

        ##########################     Visualization   #########################
        # optional visualization hook
        # geometry_plotting()
        # sholl_plotting()
        # break
    save_features(summary, output_root)
