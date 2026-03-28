import pyrealsense2 as rs
import numpy as np
import open3d as o3d
import cv2
import copy
import time
from collections import deque
from scipy.spatial.transform import Rotation as R
from scipy.optimize import minimize

class Enhanced3DCapture:
    def __init__(self):
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.depth_scale = None
        
        # TSDF Volume統合用パラメータ
        self.voxel_size = 0.004  # より細かいボクセル
        self.sdf_trunc = 0.04
        
        # Open3Dバージョンに応じたTSDF Volume作成
        try:
            self.volume = o3d.pipelines.integration.ScalableTSDFVolume(
                voxel_length=self.voxel_size,
                sdf_trunc=self.sdf_trunc,
                color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8
            )
        except AttributeError:
            # 古いバージョンのOpen3D用
            self.volume = o3d.integration.ScalableTSDFVolume(
                voxel_length=self.voxel_size,
                sdf_trunc=self.sdf_trunc,
                color_type=o3d.integration.TSDFVolumeColorType.RGB8
            )
        
        # マルチフレーム平均化用
        self.frame_buffer_size = 5
        self.depth_buffer = deque(maxlen=self.frame_buffer_size)
        self.color_buffer = deque(maxlen=self.frame_buffer_size)
        
        # カメラトラッキング用
        self.camera_poses = []
        self.current_pose = np.eye(4)
        self.previous_depth = None
        self.previous_color = None
        
        # 視点定義（より密な撮影）
        self.view_definitions = []
        for i in range(120):  # 120視点に増加
            angle = i * 3.0  # 3度刻み
            self.view_definitions.append({
                "id": i + 1,
                "name": f"View {i + 1}",
                "angle": f"{angle:.1f}°"
            })
        
        self.captured_data = {}
        self.auto_capture_active = False
        
        # より高解像度の設定
        self.config.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
        self.config.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, 30)
        
        self.align = rs.align(rs.stream.color)
        
        # 高度なポストプロセスフィルタ
        self.setup_advanced_filters()
        
    def setup_advanced_filters(self):
        """高度なRealSenseフィルタを設定"""
        self.decimation_filter = rs.decimation_filter()
        self.decimation_filter.set_option(rs.option.filter_magnitude, 1)
        
        self.spatial_filter = rs.spatial_filter()
        self.spatial_filter.set_option(rs.option.filter_magnitude, 5)
        self.spatial_filter.set_option(rs.option.filter_smooth_alpha, 1)
        self.spatial_filter.set_option(rs.option.filter_smooth_delta, 50)
        
        self.temporal_filter = rs.temporal_filter()
        self.temporal_filter.set_option(rs.option.filter_smooth_alpha, 0.4)
        self.temporal_filter.set_option(rs.option.filter_smooth_delta, 20)
        
        self.hole_filling_filter = rs.hole_filling_filter()
        self.hole_filling_filter.set_option(rs.option.holes_fill, 1)
        
        # threshold filter for noise reduction
        self.threshold_filter = rs.threshold_filter()
        self.threshold_filter.set_option(rs.option.min_distance, 0.05)
        self.threshold_filter.set_option(rs.option.max_distance, 1.0)
        
    def start(self):
        profile = self.pipeline.start(self.config)
        depth_sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()
        
        # 深度センサーの精度を向上
        if depth_sensor.supports(rs.option.accuracy):
            depth_sensor.set_option(rs.option.accuracy, 3)  # 最高精度
        if depth_sensor.supports(rs.option.confidence_threshold):
            depth_sensor.set_option(rs.option.confidence_threshold, 1)  # 低ノイズ
        
        print(f"Depth scale: {self.depth_scale}")
        
        # ウォームアップ
        for _ in range(50):
            self.pipeline.wait_for_frames()
        print("Enhanced camera ready")
    
    def apply_advanced_depth_filtering(self, depth_frame):
        """高度な深度フィルタリング"""
        # 順序重要：decimation -> spatial -> temporal -> hole_filling -> threshold
        depth_frame = self.decimation_filter.process(depth_frame)
        depth_frame = self.spatial_filter.process(depth_frame)
        depth_frame = self.temporal_filter.process(depth_frame)
        depth_frame = self.hole_filling_filter.process(depth_frame)
        depth_frame = self.threshold_filter.process(depth_frame)
        
        return depth_frame
    
    def capture_multi_frame_average(self):
        """複数フレームを平均化してノイズを削減"""
        frames_captured = 0
        depth_accumulator = None
        color_accumulator = None
        
        # 連続5フレームをキャプチャして平均化
        for _ in range(self.frame_buffer_size):
            frames = self.pipeline.wait_for_frames()
            aligned_frames = self.align.process(frames)
            
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            
            if not depth_frame or not color_frame:
                continue
                
            # 高度なフィルタリング適用
            depth_frame = self.apply_advanced_depth_filtering(depth_frame)
            
            depth_intrinsics = depth_frame.profile.as_video_stream_profile().intrinsics
            
            depth_image = np.asanyarray(depth_frame.get_data()).astype(np.float32)
            color_image = np.asanyarray(color_frame.get_data()).astype(np.float32)
            
            if depth_accumulator is None:
                depth_accumulator = depth_image
                color_accumulator = color_image
            else:
                depth_accumulator += depth_image
                color_accumulator += color_image
            
            frames_captured += 1
            time.sleep(0.02)  # 短い待機で連続フレーム取得
        
        if frames_captured > 0:
            # 平均化
            depth_averaged = (depth_accumulator / frames_captured).astype(np.uint16)
            color_averaged = (color_accumulator / frames_captured).astype(np.uint8)
            
            # bilateral filterを深度データに適用（float32に変換してから）
            depth_float = depth_averaged.astype(np.float32)
            depth_filtered = cv2.bilateralFilter(depth_float, 9, 75, 75)
            depth_averaged = depth_filtered.astype(np.uint16)
            
            return depth_averaged, color_averaged, depth_intrinsics
        
        return None, None, None
    
    def estimate_camera_pose(self, current_depth, current_color, depth_intrinsics):
        """カメラポーズ推定（簡易版ICP + 特徴点マッチング）"""
        if self.previous_depth is None:
            self.previous_depth = current_depth
            self.previous_color = current_color
            return self.current_pose
        
        try:
            # RGBD Odometry for pose estimation
            depth_o3d_prev = o3d.geometry.Image(self.previous_depth)
            color_o3d_prev = o3d.geometry.Image(self.previous_color)
            depth_o3d_curr = o3d.geometry.Image(current_depth)
            color_o3d_curr = o3d.geometry.Image(current_color)
            
            rgbd_prev = o3d.geometry.RGBDImage.create_from_color_and_depth(
                color_o3d_prev, depth_o3d_prev, depth_scale=1.0/self.depth_scale, depth_trunc=0.5
            )
            rgbd_curr = o3d.geometry.RGBDImage.create_from_color_and_depth(
                color_o3d_curr, depth_o3d_curr, depth_scale=1.0/self.depth_scale, depth_trunc=0.5
            )
            
            # RGBD Odometry
            option = o3d.pipelines.odometry.OdometryOption()
            option.depth_diff_max = 0.05
            option.depth_min = 0.05
            option.depth_max = 1.0
            
            # 実際のカメラ内部パラメータを使用
            intrinsic = o3d.camera.PinholeCameraIntrinsic(
                depth_intrinsics.width, depth_intrinsics.height,
                depth_intrinsics.fx, depth_intrinsics.fy,
                depth_intrinsics.ppx, depth_intrinsics.ppy
            )
            
            success, trans, info = o3d.pipelines.odometry.compute_rgbd_odometry(
                rgbd_prev, rgbd_curr, intrinsic, np.eye(4),
                o3d.pipelines.odometry.RGBDOdometryJacobianFromColorTerm(), option
            )
            
            if success:
                self.current_pose = np.dot(self.current_pose, trans)
            
            self.previous_depth = current_depth
            self.previous_color = current_color
            
        except Exception as e:
            # フォールバック：恒等変換
            print(f"Pose estimation failed: {e}")
            pass
        
        return self.current_pose.copy()
    
    def integrate_frame_to_tsdf(self, depth_image, color_image, depth_intrinsics, pose):
        """TSDF Volumeにフレームを統合"""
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
        
        # TSDF Volumeに統合
        self.volume.integrate(rgbd, camera_intrinsic, np.linalg.inv(pose))
    
    def auto_capture_enhanced_views(self):
        """強化された自動キャプチャ"""
        print("\n=== Starting Enhanced 120-View Capture ===")
        print("Multi-frame averaging + TSDF integration")
        
        self.auto_capture_active = True
        start_time = time.time()
        
        for i in range(120):
            if not self.auto_capture_active:
                break
                
            current_view = self.view_definitions[i]
            print(f"\nCapturing view {i+1}/120: {current_view['name']} ({current_view['angle']})")
            
            # マルチフレーム平均化キャプチャ
            depth_avg, color_avg, depth_intrinsics = self.capture_multi_frame_average()
            
            if depth_avg is None:
                print(f"Failed to capture view {i+1}")
                continue
            
            # カメラポーズ推定
            pose = self.estimate_camera_pose(depth_avg, color_avg, depth_intrinsics)
            self.camera_poses.append(pose.copy())
            
            # TSDF統合
            self.integrate_frame_to_tsdf(depth_avg, color_avg, depth_intrinsics, pose)
            
            self.captured_data[i+1] = {
                'depth': depth_avg,
                'color': color_avg,
                'pose': pose,
                'intrinsics': depth_intrinsics
            }
            
            print(f"✓ View {i+1} integrated into TSDF volume")
            
            if i < 119:
                time.sleep(0.3)  # 短縮された待機時間
        
        elapsed_time = time.time() - start_time
        print(f"\n=== Enhanced Capture Completed ===")
        print(f"Total time: {elapsed_time:.1f} seconds")
        print(f"Views captured: {len(self.captured_data)}/120")
        
        self.auto_capture_active = False
        return len(self.captured_data) > 10
    
    def extract_enhanced_mesh(self):
        """TSDF VolumeからMarchingCubesで高品質メッシュ抽出"""
        print("\n=== Extracting Enhanced Mesh ===")
        
        try:
            # TSDF Volumeからメッシュ抽出
            mesh = self.volume.extract_triangle_mesh()
        except Exception as e:
            print(f"Failed to extract mesh: {e}")
            return None
            
        print(f"Initial mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")
        
        if len(mesh.vertices) == 0:
            print("Failed to extract mesh from TSDF volume")
            return None
        
        # 高度なメッシュクリーニング
        mesh = self.advanced_mesh_cleaning(mesh)
        
        return mesh
    
    def advanced_mesh_cleaning(self, mesh):
        """高度なメッシュクリーニングと後処理"""
        print("Applying advanced mesh cleaning...")
        
        # 1. 基本クリーニング
        mesh.remove_duplicated_vertices()
        mesh.remove_duplicated_triangles()
        mesh.remove_degenerate_triangles()
        mesh.remove_unreferenced_vertices()
        
        # 2. 統計的外れ値除去（色情報がある場合のみ）
        if mesh.has_vertex_colors():
            mesh, _ = mesh.remove_vertices_by_mask(
                np.asarray(mesh.vertex_colors).sum(axis=1) > 0.1
            )
        
        # 3. 小さな非連結成分を除去
        triangle_clusters, cluster_n_triangles, cluster_area = (
            mesh.cluster_connected_triangles()
        )
        triangle_clusters = np.asarray(triangle_clusters)
        cluster_n_triangles = np.asarray(cluster_n_triangles)
        
        # 最大クラスターのみ保持
        largest_cluster_idx = cluster_n_triangles.argmax()
        triangles_to_remove = triangle_clusters != largest_cluster_idx
        mesh.remove_triangles_by_mask(triangles_to_remove)
        mesh.remove_unreferenced_vertices()
        
        # 4. 法線の再計算と向き調整
        mesh.compute_vertex_normals()
        mesh.compute_triangle_normals()
        
        # 5. 多段階スムージング
        # Laplacianスムージング
        mesh = mesh.filter_smooth_laplacian(number_of_iterations=3, lambda_filter=0.5)
        
        # Taubinスムージング（より高品質）
        mesh = mesh.filter_smooth_taubin(number_of_iterations=10, lambda_filter=0.53, mu=-0.53)
        
        # 6. メッシュ簡素化（必要に応じて）
        target_triangles = min(50000, len(mesh.triangles))
        if len(mesh.triangles) > target_triangles:
            mesh = mesh.simplify_quadric_decimation(target_triangles)
        
        # 7. 最終的な法線再計算
        mesh.compute_vertex_normals()
        mesh.compute_triangle_normals()
        
        print(f"Cleaned mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")
        
        return mesh
    
    def remove_table_plane_advanced(self, mesh):
        """高度なテーブル除去"""
        print("Advanced table plane removal...")
        
        # メッシュから点群に変換
        pcd = mesh.sample_points_uniformly(number_of_points=10000)
        
        # RANSACで平面検出
        plane_model, inliers = pcd.segment_plane(
            distance_threshold=0.005,  # より厳密な閾値
            ransac_n=3,
            num_iterations=2000
        )
        
        normal = np.array(plane_model[:3])
        
        # 水平面（テーブル）の判定を厳密化
        if normal[2] > 0.85:  # より厳密な水平判定
            # 平面上の点を除去
            object_pcd = pcd.select_by_index(inliers, invert=True)
            
            # クラスタリングで最大オブジェクトを特定
            labels = np.array(object_pcd.cluster_dbscan(eps=0.02, min_points=10))
            max_label = labels.max()
            
            if max_label >= 0:
                # 最大クラスターのみ保持
                largest_cluster_idx = np.argmax(np.bincount(labels[labels >= 0]))
                object_pcd = object_pcd.select_by_index(np.where(labels == largest_cluster_idx)[0])
            
            print(f"Table removed: {len(pcd.points)} -> {len(object_pcd.points)} points")
            
            # 点群からメッシュ再生成
            object_pcd.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.01, max_nn=30)
            )
            object_pcd.orient_normals_consistent_tangent_plane(k=30)
            
            mesh_clean, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                object_pcd, depth=11, width=0, scale=1.1, linear_fit=False
            )
            
            return mesh_clean
        
        return mesh
    
    def stop(self):
        self.pipeline.stop()

def main():
    capture = Enhanced3DCapture()
    capture.start()
    
    print("\n=== Enhanced 3D Capture System ===")
    print("Features:")
    print("- Multi-frame averaging (5 frames)")
    print("- Advanced RealSense filtering")
    print("- TSDF Volume integration")
    print("- Camera pose tracking")
    print("- 120-view dense capture")
    print("- Advanced mesh cleaning")
    
    print("\nControls:")
    print("- SPACE: Start enhanced capture")
    print("- ESC: Cancel capture")
    print("- q: Quit")
    print("\nReady for enhanced capture...")
    
    try:
        while True:
            # プレビュー表示
            try:
                depth_img, color_img, _ = capture.capture_multi_frame_average()
                
                if color_img is not None:
                    # uint8に変換して表示
                    if color_img.dtype != np.uint8:
                        color_img = color_img.astype(np.uint8)
                    
                    status_text = "Enhanced Ready - Press SPACE for 120-view capture"
                    color_bgr = (0, 255, 0)
                    
                    cv2.putText(color_img, status_text, (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_bgr, 2)
                    cv2.putText(color_img, f"Captured: {len(capture.captured_data)}/120", (10, 60), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_bgr, 2)
                    
                    cv2.imshow('Enhanced 3D Capture', color_img)
                    
            except Exception as e:
                print(f"Preview error: {e}")
                time.sleep(0.1)
                continue
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' ') and not capture.auto_capture_active:
                print("\nStarting enhanced capture...")
                cv2.destroyAllWindows()
                
                success = capture.auto_capture_enhanced_views()
                
                if success:
                    print("\n=== Starting Enhanced Processing ===")
                    
                    # TSDFからメッシュ抽出
                    enhanced_mesh = capture.extract_enhanced_mesh()
                    
                    if enhanced_mesh is None:
                        print("Enhanced mesh extraction failed")
                        break
                    
                    # 高度なテーブル除去
                    final_mesh = capture.remove_table_plane_advanced(enhanced_mesh)
                    
                    print("\n=== Enhanced Result ===")
                    print(f"Final enhanced mesh: {len(final_mesh.vertices)} vertices, {len(final_mesh.triangles)} triangles")
                    
                    # 結果表示
                    o3d.visualization.draw_geometries([final_mesh], 
                                                   window_name="Enhanced 3D Reconstructed Object")
                    
                    # 保存
                    save = input("Save enhanced mesh? (y/n): ")
                    if save.lower() == 'y':
                        mesh_filename = "enhanced_object_mesh.ply"
                        stl_filename = "enhanced_object_mesh.stl"
                        
                        o3d.io.write_triangle_mesh(mesh_filename, final_mesh)
                        o3d.io.write_triangle_mesh(stl_filename, final_mesh)
                        
                        print(f"Enhanced mesh saved:")
                        print(f"  PLY: {mesh_filename}")
                        print(f"  STL: {stl_filename}")
                
                break
                
            elif key == 27:  # ESC
                if capture.auto_capture_active:
                    capture.auto_capture_active = False
                    
            elif key == ord('q'):
                break
                
    finally:
        capture.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
