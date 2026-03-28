import pyrealsense2 as rs
import numpy as np
import open3d as o3d
import cv2
import copy
import time

class Auto100ViewCapture:
    def __init__(self):
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.depth_scale = None
        
        # 100視点の定義
        self.view_definitions = []
        for i in range(100):
            angle = i * 3.6  # 3.6度刻みで360度を100分割
            self.view_definitions.append({
                "id": i + 1,
                "name": f"View {i + 1}",
                "angle": f"{angle:.1f}°"
            })
        
        self.captured_views = {}
        self.current_view_index = 0
        self.auto_capture_active = False
        
        self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        
        self.align = rs.align(rs.stream.color)
        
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
        print(f"Registering point clouds... (points: {len(source.points)})")
        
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
        
        return result_icp.transformation, result_icp.fitness
    
    def auto_capture_100_views(self):
        """0.5秒間隔で100回自動キャプチャ"""
        print("\n=== Starting automatic 100-view capture ===")
        print("Capturing 100 views with 0.5 second intervals...")
        
        self.auto_capture_active = True
        start_time = time.time()
        
        for i in range(100):
            if not self.auto_capture_active:  # キャンセルされた場合
                break
                
            current_view = self.view_definitions[i]
            print(f"\nCapturing view {i+1}/100: {current_view['name']} ({current_view['angle']})")
            
            # ポイントクラウドをキャプチャ
            pcd, _ = self.capture_single_view()
            
            if len(pcd.points) < 1000:
                print(f"Warning: View {i+1} has too few points ({len(pcd.points)})")
            
            # 前処理
            pcd_clean = self.preprocess_pointcloud(pcd)
            self.captured_views[i+1] = pcd_clean
            
            print(f"✓ View {i+1} captured ({len(pcd_clean.points)} points)")
            
            # 0.5秒待機（最後の撮影では待機しない）
            if i < 99:
                time.sleep(0.5)
        
        elapsed_time = time.time() - start_time
        print(f"\n=== Capture completed ===")
        print(f"Total time: {elapsed_time:.1f} seconds")
        print(f"Views captured: {len(self.captured_views)}/100")
        
        self.auto_capture_active = False
        return len(self.captured_views) > 0
    
    def integrate_all_views(self):
        print("\n=== Integrating all captured views ===")
        
        if 1 not in self.captured_views:
            print("Reference view (View 1) not captured")
            return None
        
        reference_pcd = copy.deepcopy(self.captured_views[1])
        combined_pcd = copy.deepcopy(reference_pcd)
        
        print("Reference view (View 1) set")
        successful_integrations = 1
        
        # 進行状況を10%刻みで表示
        total_views = len(self.captured_views) - 1  # 参照ビューを除く
        progress_step = max(1, total_views // 10)
        
        for view_id in range(2, len(self.captured_views) + 1):
            if view_id not in self.captured_views:
                continue
                
            if (view_id - 2) % progress_step == 0:
                progress = ((view_id - 2) / total_views) * 100
                print(f"Integration progress: {progress:.0f}%")
            
            source_pcd = copy.deepcopy(self.captured_views[view_id])
            transformation, fitness = self.register_to_reference(source_pcd, reference_pcd)
            
            if fitness > 0.2:  # 閾値を少し下げて、より多くのビューを統合
                source_pcd.transform(transformation)
                combined_pcd += source_pcd
                successful_integrations += 1
                print(f"✓ View {view_id} integrated (fitness: {fitness:.3f})")
            else:
                print(f"✗ View {view_id} skipped (fitness: {fitness:.3f})")
        
        print(f"\nIntegration complete:")
        print(f"  Successful integrations: {successful_integrations}/{len(self.captured_views)}")
        print(f"  Total points: {len(combined_pcd.points)}")
        
        # ダウンサンプリングでデータを軽量化
        combined_pcd = combined_pcd.voxel_down_sample(voxel_size=0.002)
        print(f"  After deduplication: {len(combined_pcd.points)} points")
        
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
    capture = Auto100ViewCapture()
    capture.start()
    
    print("\n=== 100-View Automatic Capture System ===")
    print("Automatic capture of 100 views at 0.5 second intervals")
    
    print("\nControls:")
    print("- SPACE: Start automatic 100-view capture")
    print("- ESC: Cancel capture (during auto capture)")
    print("- q: Quit")
    print("\nReady for capture. Press SPACE to start...")
    
    try:
        while True:
            pcd, color_image = capture.capture_single_view()
            
            # 現在の状態を画面に表示
            if capture.auto_capture_active:
                status_text = f"AUTO CAPTURE ACTIVE - View {len(capture.captured_views)}/100"
                color = (0, 255, 255)  # 黄色
            else:
                status_text = "Ready - Press SPACE to start 100-view capture"
                color = (0, 255, 0)  # 緑色
            
            info_lines = [
                status_text,
                f"Captured views: {len(capture.captured_views)}/100",
            ]
            
            for i, line in enumerate(info_lines):
                y_pos = 30 + i * 25
                cv2.putText(color_image, line, (10, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            cv2.imshow('100-View Auto Capture', color_image)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' ') and not capture.auto_capture_active:
                # 自動キャプチャ開始
                print("\nStarting automatic capture...")
                cv2.destroyAllWindows()  # ウィンドウを一時的に閉じる
                
                success = capture.auto_capture_100_views()
                
                if success and len(capture.captured_views) >= 3:
                    print("\n=== Starting integration process ===")
                    
                    # 統合処理
                    combined_pcd = capture.integrate_all_views()
                    
                    if combined_pcd is None:
                        print("Integration failed")
                        break
                    
                    # テーブル平面を除去
                    object_pcd = capture.remove_table_plane(combined_pcd)
                    
                    if len(object_pcd.points) < 1000:
                        print("Insufficient object points for mesh generation")
                        break
                    
                    # 最終メッシュ生成
                    final_mesh = capture.generate_final_mesh(object_pcd)
                    
                    print("\n=== 100-View Integration Result ===")
                    print(f"Final mesh: {len(final_mesh.vertices)} vertices, {len(final_mesh.triangles)} triangles")
                    
                    # 結果を表示
                    o3d.visualization.draw_geometries([final_mesh], 
                                                   window_name="100-View Reconstructed Object")
                    
                    # 保存確認
                    save = input("Save final mesh? (y/n): ")
                    if save.lower() == 'y':
                        mesh_filename = "100view_object_mesh.ply"
                        stl_filename = "100view_object_mesh.stl"
                        
                        o3d.io.write_triangle_mesh(mesh_filename, final_mesh)
                        o3d.io.write_triangle_mesh(stl_filename, final_mesh)
                        
                        print(f"Saved:")
                        print(f"  PLY: {mesh_filename}")
                        print(f"  STL: {stl_filename}")
                
                break
                
            elif key == 27:  # ESC key
                if capture.auto_capture_active:
                    print("Capture cancelled by user")
                    capture.auto_capture_active = False
                
            elif key == ord('q'):
                break
                
    finally:
        capture.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
