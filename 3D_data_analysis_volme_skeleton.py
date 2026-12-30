import numpy as np
import trimesh
from scipy.ndimage import distance_transform_edt, gaussian_filter, label
from skimage.morphology import skeletonize
import pyvista as pv


def analyze_geometry(mesh):
    """メッシュ化した後に立体構造の穴の有無、容積、表面積を計算"""
    # 穴の有無(T/F),容積,表面積の計算
    is_watertight = mesh.is_watertight
    volume = mesh.volume
    surface_area = mesh.area

    # 結果をターミナルに出力
    print("\n--- 1. 幾何学解析結果 ---")
    if is_watertight:
        print("ステータス : 隙間なし")
    else:
        print("ステータス : 穴の存在確認。※容積が不正確になる可能性有")

    print(f"容積   : {volume:,.2f} mm^3")
    print(f"表面積 : {surface_area:,.2f} mm^2")

    # 辞書型にして返す
    return {
        "is_watertight": is_watertight,
        "volume": volume,
        "surface_area": surface_area,
    }

def extract_nest_network(mesh, voxel_pitch=2.0, sigma=3.5, radius_ratio=0.60):
    """
    ボクセル化→平滑化→骨格化で、部屋と通路を分類・カウントする
    voxel_pitch : voxelの1辺の長さ
    sigma        : ぼかしの強度
    radius_ratio : 最大半径の閾値 (部屋と通路をわける半径の閾値)
    """
    # 計算過程を記載(いつ解析が完了するかの目印となる)
    print("\n--- 2. 骨格・ネットワーク抽出プロセス ---")
    print(f"ボクセル化 (解像度: {voxel_pitch}mm)...")
    voxelized = mesh.voxelized(pitch=voxel_pitch)
    grid = voxelized.matrix

    print("表面を平滑化")
    smoothed = gaussian_filter(grid.astype(float), sigma=sigma)
    grid = smoothed > 0.4

    print("壁からの距離を計算")
    dist_matrix = distance_transform_edt(grid) * voxel_pitch
    max_r = dist_matrix.max()
    # 部屋と通路の基準となる、最大半径の60%を取得する。それ以下の半径は通路となる
    radius_threshold = max_r * radius_ratio

    print("骨格線を抽出")
    skeleton = skeletonize(grid)

    print("部屋と通路に分割")
    skel_indices = np.argwhere(skeleton)
    skel_distances = dist_matrix[skeleton]
    skel_real_coords = trimesh.transformations.transform_points(
        skel_indices, voxelized.transform
    )

    is_chamber = skel_distances >= radius_threshold
    chamber_indices = skel_indices[is_chamber]
    chamber_points = skel_real_coords[is_chamber]
    tunnel_points = skel_real_coords[~is_chamber]

    # 部屋と判定された点をクラスタリングして部屋数をカウント
    chamber_grid = np.zeros_like(grid, dtype=bool)
    for idx in chamber_indices:
        chamber_grid[tuple(idx)] = True

    _, num_rooms = label(chamber_grid)

    # 結果をターミナルに出力
    print("\n【ネットワーク解析結果】")
    print(f" -> 部屋の判定基準（閾値）         : {radius_threshold:.2f} mm 以上")
    print(f" -> 部屋と判定された点の合計       : {len(chamber_points)} 個")
    print(f" -> 実際の部屋の数（クラスタ数）   : 【 {num_rooms} 部屋 】")
    print(f" -> 通路と判定された点の合計       : {len(tunnel_points)} 個")

    # 結果を返す
    return chamber_points, tunnel_points, num_rooms

def visualize_results(mesh, chamber_points, tunnel_points):
    """元の3Dメッシュと抽出した部屋・通路の骨格をPyVistaで重ねて表示する"""
    pv_mesh = pv.wrap(mesh)
    plotter = pv.Plotter()

    # 巣の外形（中身が見えるように半透明に設定）
    plotter.add_mesh(pv_mesh, color="saddlebrown", style="surface", opacity=0.2)

    # 部屋と通路の骨格ポイントを描画
    if len(chamber_points) > 0:
        plotter.add_points(
            chamber_points,
            color="gold",
            point_size=15,
            render_points_as_spheres=True,
            name="Chambers",
        )

    if len(tunnel_points) > 0:
        plotter.add_points(
            tunnel_points,
            color="cyan",
            point_size=8,
            render_points_as_spheres=True,
            name="Tunnels",
        )

    plotter.add_axes()
    plotter.add_legend([("Chamber (Room)", "gold"), ("Tunnel (Path)", "cyan")])
    plotter.show()

def main():
    # ==========================================
    # 設定エリア：読み込むSTLファイルとパラメータ
    # ==========================================
    file_path = "data/sample_nest.stl"  # dataフォルダ内のSTLファイルを指定
    voxel_pitch = 2.0   # ボクセルの1辺のサイズ変更
    sigma = 3.5         # 平滑化のぼかしの強度変更
    radius_ratio = 0.60   # 巣部屋との区別のための基準値変更

    print(f"[{file_path}] を読み込んでいます...")
    mesh = trimesh.load(file_path)

    # 1. 容積・表面積の計測
    analyze_geometry(mesh)

    # 2. 部屋・通路の骨格抽出
    chamber_points, tunnel_points, _ = extract_nest_network(
        mesh, voxel_pitch=voxel_pitch, sigma=sigma, radius_ratio=radius_ratio,
    )

    # 3. 3D視覚化
    visualize_results(mesh, chamber_points, tunnel_points)

if __name__ == "__main__":
    main()