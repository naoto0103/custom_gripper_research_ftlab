import pyrealsense2 as rs
import numpy as np
import open3d as o3d
import cv2
import copy

class Fixed8ViewCapture:
    def __init__(self):
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.depth_scale = None
        
        # 8視点の定義（英語版）
        self.view_definitions = [
            {"id": 1, "name": "Front", "angle": "0°", "instruction": "Capture from front of object"},
            {"id": 2, "name": "Left Side", "angle": "-90°", "instruction": "Capture from left side of object"},
            {"id": 3, "name": "Back", "angle": "180°", "instruction": "Capture from back of object"},
            {"id": 4, "name": "Right Side", "angle": "90°", "instruction": "Capture from right side of object"},
            {"id": 5, "name": "Front Top", "angle": "45°,0°", "instruction": "Capture from front-top 45° angle"},
            {"id": 6, "name": "Left Top", "angle": "45°,-90°", "instruction": "Capture from left-top 45° angle"},
            {"id": 7, "name": "Back Top", "angle": "45°,180°", "instruction": "Capture from back-top 45° angle"},
            {"id": 8, "name": "Right Top", "angle": "45°,90°", "instruction": "Capture from right-top 45° angle"}
        ]
        
        self.captured_views = {}
        self.current_view_index = 0
        
        self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        
        self.align = rs.align(rs.stream.color)
        
    # [capture_single_view, preprocess_pointcloud, register_to_reference, 
    #  integrate_all_views, remove_table_plane, generate_final_mesh 関数は同じ]
    
    def start(self):
        profile = self.pipeline.start(self.config)
        depth_sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()
        
        print(f"Depth scale: {self.depth_scale}")
        for _ in range(30):
            self.pipeline.wait_for_frames()
        print("Camera ready")
    
    def get_current_view_info(self):
        if self.current_view_index >= len(self.view_definitions):
            return None
        return self.view_definitions[self.current_view_index]
    
    def capture_single_view(self):
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)
        
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()
        
        depth_frame = rs.spatial_filter().process(depth_frame)
        depth_frame = rs.temporal_filter().process(depth_frame)
        
        depth_intrinsics = depth_frame.profile.as_video_stream_profile().intrinsics
        
        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())
        
        depth_o3d = o3d.geometry.Image(depth_image)
        color_o3d = o3d.geometry.Image(color_image)
        
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d, depth_o3d,
            depth_scale=1.0/self.depth_scale,
            depth_trunc=0.5,
            convert_rgb_to_intensity=False
        )
        
        camera_intrinsic = o3d.camera.PinholeCameraIntrinsic(
            depth_intrinsics.width, depth_intrinsics.height,
            depth_intrinsics.fx, depth_intrinsics.fy,
            depth_intrinsics.ppx, depth_intrinsics.ppy
        )
        
        pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
            rgbd, camera_intrinsic
        )
        
        return pcd, color_image
    
    def preprocess_pointcloud(self, pcd):
        pcd_clean, _ = pcd.remove_statistical_outlier(
            nb_neighbors=20, std_ratio=2.0
        )
        pcd_down = pcd_clean.voxel_down_sample(voxel_size=0.003)
        return pcd_down
    
    def register_to_reference(self, source, reference, threshold=0.02):
        print("Registering point clouds...")
        
        source.estimate_normals()
        reference.estimate_normals()
        
        source_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            source, o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=100)
        )
        reference_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            reference, o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=100)
        )
        
        result_ransac = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            source, reference, source_fpfh, reference_fpfh,
            mutual_filter=True,
            max_correspondence_distance=threshold,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
            ransac_n=3,
            checkers=[
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(threshold)
            ],
            criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999)
        )
        
        result_icp = o3d.pipelines.registration.registration_icp(
            source, reference, threshold, result_ransac.transformation,
            o3d.pipelines.registration.TransformationEstimationPointToPoint()
        )
        
        print(f"Registration fitness: {result_icp.fitness:.3f}")
        return result_icp.transformation, result_icp.fitness
    
    def integrate_all_views(self):
        print("\n=== Integrating 8 views ===")
        
        if 1 not in self.captured_views:
            print("Reference view (front) not captured")
            return None
        
        reference_pcd = copy.deepcopy(self.captured_views[1])
        combined_pcd = copy.deepcopy(reference_pcd)
        
        print("Reference view (front) set")
        
        for view_id in [2, 3, 4, 5, 6, 7, 8]:
            if view_id not in self.captured_views:
                print(f"View {view_id} skipped")
                continue
                
            view_info = self.view_definitions[view_id-1]
            print(f"Integrating view {view_id} ({view_info['name']})...")
            
            source_pcd = copy.deepcopy(self.captured_views[view_id])
            transformation, fitness = self.register_to_reference(source_pcd, reference_pcd)
            
            if fitness > 0.3:
                source_pcd.transform(transformation)
                combined_pcd += source_pcd
                print(f"✓ Success (fitness: {fitness:.3f})")
            else:
                print(f"✗ Failed (fitness: {fitness:.3f}) - skipped")
        
        print(f"Integration complete: {len(combined_pcd.points)} points")
        
        combined_pcd = combined_pcd.voxel_down_sample(voxel_size=0.002)
        print(f"After deduplication: {len(combined_pcd.points)} points")
        
        return combined_pcd
    
    def remove_table_plane(self, pcd):
        print("Removing table plane...")
        
        plane_model, inliers = pcd.segment_plane(
            distance_threshold=0.01,
            ransac_n=3,
            num_iterations=1000
        )
        
        normal = np.array(plane_model[:3])
        
        if normal[2] > 0.7:
            object_pcd = pcd.select_by_index(inliers, invert=True)
            print(f"Table removed: {len(pcd.points)} -> {len(object_pcd.points)} points")
            return object_pcd
        
        return pcd
    
    def generate_final_mesh(self, pcd):
        print("Generating final mesh...")
        
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=0.01, max_nn=30
            )
        )
        
        pcd.orient_normals_consistent_tangent_plane(k=30)
        
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=10, width=0, scale=1.1, linear_fit=False
        )
        
        print(f"Generated mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")
        
        vertices_to_remove = densities < np.quantile(densities, 0.05)
        mesh.remove_vertices_by_mask(vertices_to_remove)
        
        mesh = mesh.filter_smooth_laplacian(number_of_iterations=10)
        mesh.compute_vertex_normals()
        
        return mesh
    
    def stop(self):
        self.pipeline.stop()

def main():
    capture = Fixed8ViewCapture()
    capture.start()
    
    print("\n=== 8-View Fixed Capture System ===")
    print("Capture from 8 predefined viewpoints")
    print("\nPlanned views:")
    for view in capture.view_definitions:
        print(f"  {view['id']}. {view['name']} ({view['angle']})")
    
    print("\nControls:")
    print("- SPACE: Capture current view")
    print("- s: Skip current view")
    print("- Auto integration after all views")
    print("- q: Quit")
    
    try:
        while True:
            current_view = capture.get_current_view_info()
            
            if current_view is None:
                print("\n=== All views captured ===")
                
                if len(capture.captured_views) < 3:
                    print("Too few views captured (minimum 3 required)")
                    break
                
                combined_pcd = capture.integrate_all_views()
                
                if combined_pcd is None:
                    print("Integration failed")
                    break
                
                object_pcd = capture.remove_table_plane(combined_pcd)
                
                if len(object_pcd.points) < 1000:
                    print("Insufficient object points")
                    break
                
                final_mesh = capture.generate_final_mesh(object_pcd)
                
                print("\n=== 8-View Integration Result ===")
                #final_mesh.paint_uniform_color([0.7, 0.7, 0.7])
                o3d.visualization.draw_geometries([final_mesh], 
                                               window_name="8-View Reconstructed Object")
                
                save = input("Save final mesh? (y/n): ")
                if save.lower() == 'y':
                    mesh_filename = "8view_object_mesh.ply"
                    stl_filename = "8view_object_mesh.stl"
                    
                    o3d.io.write_triangle_mesh(mesh_filename, final_mesh)
                    o3d.io.write_triangle_mesh(stl_filename, final_mesh)
                    
                    print(f"Saved:")
                    print(f"  PLY: {mesh_filename}")
                    print(f"  STL: {stl_filename}")
                
                break
            
            pcd, color_image = capture.capture_single_view()
            
            # 英語での情報表示
            info_lines = [
                f"View {current_view['id']}/8: {current_view['name']}",
                f"Angle: {current_view['angle']}",
                f"Captured: {len(capture.captured_views)}/8",
                current_view['instruction']
            ]
            
            for i, line in enumerate(info_lines):
                y_pos = 30 + i * 25
                cv2.putText(color_image, line, (10, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            cv2.imshow('8-View Fixed Capture', color_image)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' '):
                print(f"\n--- View {current_view['id']}: {current_view['name']} ---")
                
                pcd, _ = capture.capture_single_view()
                print(f"Points captured: {len(pcd.points)}")
                
                if len(pcd.points) < 1000:
                    print("Too few points. Adjust distance.")
                    continue
                
                pcd_clean = capture.preprocess_pointcloud(pcd)
                
                capture.captured_views[current_view['id']] = pcd_clean
                capture.current_view_index += 1
                
                print(f"✓ View {current_view['id']} captured")
                
                if capture.current_view_index < len(capture.view_definitions):
                    next_view = capture.view_definitions[capture.current_view_index]
                    print(f"Next: View {next_view['id']} - {next_view['instruction']}")
                else:
                    print("All views captured! Starting integration...")
                
            elif key == ord('s'):
                print(f"View {current_view['id']} skipped")
                capture.current_view_index += 1
                
            elif key == ord('q'):
                break
                
    finally:
        capture.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
