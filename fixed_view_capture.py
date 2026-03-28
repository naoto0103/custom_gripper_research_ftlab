import pyrealsense2 as rs
import numpy as np
import open3d as o3d
import cv2
import copy
import math

class FixedViewCapture:
    def __init__(self):
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.depth_scale = None
        
        # 固定撮影方向（5方向）
        self.required_views = [
            {"name": "正面", "angle": 0, "captured": False, "pcd": None},
            {"name": "右側面", "angle": 72, "captured": False, "pcd": None},
            {"name": "背面", "angle": 144, "captured": False, "pcd": None},
            {"name": "左側面", "angle": 216, "captured": False, "pcd": None},
            {"name": "右前", "angle": 288, "captured": False, "pcd": None}
        ]
        
        self.current_view_index = 0
        
        self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        
        self.align = rs.align(rs.stream.color)
    
    def start(self):
        profile = self.pipeline.start(self.config)
        depth_sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()
        
        print(f"深度スケール: {self.depth_scale}")
        for _ in range(30):
            self.pipeline.wait_for_frames()
        print("カメラ準備完了")
    
    def get_current_view_info(self):
        """現在撮影すべき視点の情報を取得"""
        return self.required_views[self.current_view_index]
    
    def get_completion_status(self):
        """撮影完了状況を取得"""
        completed = sum(1 for view in self.required_views if view["captured"])
        total = len(self.required_views)
        return completed, total
    
    def capture_single_view(self):
        """単一視点の点群を取得"""
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)
        
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()
        
        depth_frame = rs.spatial_filter().process(depth_frame)
        depth_frame = rs.temporal_filter().process(depth_frame)
        
        depth_intrinsics = depth_frame.profile.as_video_stream_profile().intrinsics
        
        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())
        
        # Open3D点群生成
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
        """点群の前処理"""
        # 統計的外れ値除去
        pcd_clean, _ = pcd.remove_statistical_outlier(
            nb_neighbors=20, std_ratio=2.0
        )
        
        # ダウンサンプリング
        pcd_down = pcd_clean.voxel_down_sample(voxel_size=0.003)
        
        return pcd_down
    
    def validate_pointcloud_quality(self, pcd, view_info):
        """点群品質の検証"""
        if len(pcd.points) < 1000:
            return False, "点群が少なすぎます（<1000点）"
        
        # 点群の分布確認（x-y平面での広がり）
        points = np.asarray(pcd.points)
        xy_range = np.max(points[:, :2], axis=0) - np.min(points[:, :2], axis=0)
        
        if np.max(xy_range) < 0.05:  # 5cm未満
            return False, "オブジェクトが小さすぎるか、遠すぎます"
        
        if np.max(xy_range) > 0.3:   # 30cm超
            return False, "撮影範囲が広すぎます"
        
        return True, "品質OK"
    
    def apply_view_transformation(self, pcd, view_info):
        """視点に応じた座標変換を適用"""
        angle_rad = math.radians(view_info["angle"])
        
        # Y軸周りの回転行列（物体を回転させる想定）
        rotation_matrix = np.array([
            [math.cos(angle_rad), 0, math.sin(angle_rad)],
            [0, 1, 0],
            [-math.sin(angle_rad), 0, math.cos(angle_rad)]
        ])
        
        # 回転行列を4x4に拡張
        transformation = np.eye(4)
        transformation[:3, :3] = rotation_matrix
        
        # 逆変換を適用（カメラが回転したと仮定してオブジェクトを元の座標系に戻す）
        inverse_transformation = np.linalg.inv(transformation)
        pcd.transform(inverse_transformation)
        
        return pcd
    
    def register_to_reference(self, source, target):
        """基準点群への位置合わせ"""
        # 法線推定
        source.estimate_normals()
        target.estimate_normals()
        
        # FPFH特徴量
        source_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            source, o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=100)
        )
        target_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            target, o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=100)
        )
        
        # RANSAC位置合わせ
        result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            source, target, source_fpfh, target_fpfh,
            mutual_filter=True,
            max_correspondence_distance=0.02,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
            ransac_n=3,
            checkers=[
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(0.02)
            ],
            criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999)
        )
        
        # ICP精密位置合わせ
        result_icp = o3d.pipelines.registration.registration_icp(
            source, target, 0.01, result.transformation,
            o3d.pipelines.registration.TransformationEstimationPointToPoint()
        )
        
        return result_icp.transformation, result_icp.fitness
    
    def process_captured_view(self):
        """現在の視点を撮影・処理"""
        current_view = self.get_current_view_info()
        
        print(f"\n--- {current_view['name']}（{current_view['angle']}度）撮影中 ---")
        
        # 点群取得
        pcd, _ = self.capture_single_view()
        
        # 品質検証
        is_valid, message = self.validate_pointcloud_quality(pcd, current_view)
        if not is_valid:
            print(f"品質エラー: {message}")
            return False
        
        # 前処理
        pcd_clean = self.preprocess_pointcloud(pcd)
        print(f"前処理後: {len(pcd_clean.points)} 点")
        
        # 座標変換適用
        pcd_transformed = self.apply_view_transformation(pcd_clean, current_view)
        
        # 撮影データ保存
        current_view["pcd"] = pcd_transformed
        current_view["captured"] = True
        
        print(f"{current_view['name']} 撮影完了")
        
        # 次の視点に進む
        self.current_view_index = (self.current_view_index + 1) % len(self.required_views)
        
        return True
    
    def integrate_all_views(self):
        """全視点の統合"""
        captured_pcds = [view["pcd"] for view in self.required_views if view["captured"]]
        
        if len(captured_pcds) < 3:
            print("少なくとも3視点必要です")
            return None
        
        print(f"\n=== {len(captured_pcds)}視点の統合処理 ===")
        
        # 最初の視点を基準とする
        combined_pcd = copy.deepcopy(captured_pcds[0])
        
        # 他の視点を順次統合
        for i, source_pcd in enumerate(captured_pcds[1:], 1):
            print(f"視点 {i+1} を統合中...")
            
            # 位置合わせ
            transformation, fitness = self.register_to_reference(source_pcd, combined_pcd)
            print(f"位置合わせ品質: {fitness:.3f}")
            
            if fitness < 0.3:  # 閾値以下の場合は警告
                print(f"警告: 視点 {i+1} の位置合わせ品質が低い")
            
            # 変換適用して統合
            source_pcd.transform(transformation)
            combined_pcd += source_pcd
        
        # 重複除去
        combined_pcd = combined_pcd.voxel_down_sample(voxel_size=0.002)
        print(f"統合完了: {len(combined_pcd.points)} 点")
        
        return combined_pcd
    
    def stop(self):
        self.pipeline.stop()

def main():
    capture = FixedViewCapture()
    capture.start()
    
    print("\n=== 固定5視点3Dスキャンシステム ===")
    print("撮影手順:")
    print("1. オブジェクトを机の中央に配置")
    print("2. 各視点で指示された角度にカメラまたはオブジェクトを配置")
    print("3. スペースキーで順次撮影")
    print("4. 全視点完了後、自動的に統合処理")
    print()
    print("操作:")
    print("- スペースキー: 現在の視点を撮影")
    print("- r: 撮影リセット")
    print("- q: 終了")
    
    try:
        while True:
            # 現在の撮影状況
            current_view = capture.get_current_view_info()
            completed, total = capture.get_completion_status()
            
            # プレビュー取得
            pcd, color_image = capture.capture_single_view()
            
            # 情報をオーバーレイ
            info_lines = [
                f"Next: {current_view['name']} ({current_view['angle']}deg)",
                f"Progress: {completed}/{total} views",
                "Press SPACE to capture"
            ]
            
            for i, line in enumerate(info_lines):
                cv2.putText(color_image, line, (10, 30 + i*30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow('Fixed View Capture', color_image)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' '):  # 撮影
                success = capture.process_captured_view()
                
                if success:
                    completed, total = capture.get_completion_status()
                    
                    if completed == total:
                        print("\n=== 全視点撮影完了！統合処理開始 ===")
                        
                        # 統合処理
                        combined_pcd = capture.integrate_all_views()
                        
                        if combined_pcd is not None:
                            # 机除去
                            plane_model, inliers = combined_pcd.segment_plane(
                                distance_threshold=0.01,
                                ransac_n=3,
                                num_iterations=1000
                            )
                            
                            object_pcd = combined_pcd.select_by_index(inliers, invert=True)
                            
                            # メッシュ生成
                            object_pcd.estimate_normals()
                            mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                                object_pcd, depth=10
                            )
                            
                            mesh = mesh.filter_smooth_laplacian(number_of_iterations=10)
                            mesh.compute_vertex_normals()
                            
                            # 結果表示
                            print("\n=== 最終結果 ===")
                            mesh.paint_uniform_color([0.7, 0.7, 0.7])
                            o3d.visualization.draw_geometries([mesh])
                            
                            # 保存
                            save = input("メッシュを保存しますか？ (y/n): ")
                            if save.lower() == 'y':
                                o3d.io.write_triangle_mesh("fixed_view_object.ply", mesh)
                                o3d.io.write_triangle_mesh("fixed_view_object.stl", mesh)
                                print("保存完了: fixed_view_object.ply/.stl")
                    else:
                        next_view = capture.get_current_view_info()
                        print(f"次は {next_view['name']}（{next_view['angle']}度）から撮影してください")
                
            elif key == ord('r'):  # リセット
                for view in capture.required_views:
                    view["captured"] = False
                    view["pcd"] = None
                capture.current_view_index = 0
                print("撮影データをリセットしました")
                
            elif key == ord('q'):
                break
    
    finally:
        capture.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
