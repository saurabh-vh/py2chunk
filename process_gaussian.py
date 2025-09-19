import numpy as np
from plyfile import PlyData
import os
import json
import argparse

def inspect_ply(input_ply_path):
    """Inspect PLY file properties and bounding box"""
    try:
        plydata = PlyData.read(input_ply_path)
        point_element_name = plydata.elements[0].name
        points = plydata[point_element_name].data
        
        print(f"Element name: {point_element_name}")
        print(f"Available properties: {points.dtype.names}")
        print(f"Number of points: {len(points)}")

        # Extract x,y,z
        x, y, z = points['x'], points['y'], points['z']
        coords = np.vstack((x, y, z)).T
        
        # Compute bounding box
        min_bounds = np.min(coords, axis=0)
        max_bounds = np.max(coords, axis=0)
        size = max_bounds - min_bounds
        center = (min_bounds + max_bounds) / 2

        print(f"Bounding box: min={min_bounds}, max={max_bounds}")
        print(f"Size: {size}")
        print(f"Center: {center}")

        return points, min_bounds, max_bounds
    except Exception as e:
        print(f"❌ Error inspecting PLY file: {e}")
        raise

def normalize_and_quantize(input_ply, output_npy):
    """Normalize and quantize PLY data to NPY format"""
    try:
        plydata = PlyData.read(input_ply)
        vertex = plydata['vertex'].data
        
        # Extract positions
        x, y, z = vertex['x'], vertex['y'], vertex['z']
        coords = np.vstack((x, y, z)).T.astype(np.float32)
        
        # Normalize to unit cube [-1,1]
        min_bounds = coords.min(axis=0)
        max_bounds = coords.max(axis=0)
        center = (min_bounds + max_bounds) / 2
        scale = (max_bounds - min_bounds).max() / 2
        coords = (coords - center) / scale  # now fits in [-1,1]
        
        # Pack SH DC as uint8 RGB
        f_dc = np.vstack((vertex['f_dc_0'], vertex['f_dc_1'], vertex['f_dc_2'])).T
        f_dc = np.clip(f_dc * 255, 0, 255).astype(np.uint8)
        
        # Opacity → uint8
        opacity = (np.clip(vertex['opacity'], 0, 1) * 255).astype(np.uint8)
        
        # Store into a compact structured array
        dtype = np.dtype([
            ('x', np.float32),
            ('y', np.float32),
            ('z', np.float32),
            ('r', np.uint8),
            ('g', np.uint8),
            ('b', np.uint8),
            ('opacity', np.uint8),
        ])
        
        out_array = np.zeros(len(coords), dtype=dtype)
        out_array['x'] = coords[:,0]
        out_array['y'] = coords[:,1]
        out_array['z'] = coords[:,2]
        out_array['r'] = f_dc[:,0]
        out_array['g'] = f_dc[:,1]
        out_array['b'] = f_dc[:,2]
        out_array['opacity'] = opacity
        
        # Save to binary .npy
        np.save(output_npy, out_array)
        print(f"✅ Saved normalized & quantized data to {output_npy}")
        
        return out_array
    except Exception as e:
        print(f"❌ Error normalizing and quantizing: {e}")
        raise

def build_octree(points, max_points_per_node=5000, max_depth=6, output_dir="octree_bins"):
    """Build octree structure from point data"""
    try:
        os.makedirs(output_dir, exist_ok=True)

        # Extract coordinates from structured array
        xyz = np.vstack([points['x'], points['y'], points['z']]).T.astype(np.float32)

        mins = xyz.min(axis=0)
        maxs = xyz.max(axis=0)

        def recurse(node_indices, xyz_points, mins, maxs, depth, node_id):
            if len(node_indices) == 0:
                return None

            # Get the actual points for this node
            node_points = points[node_indices]
            
            # Save this node
            filename = f"node_{node_id}.bin"
            filepath = os.path.join(output_dir, filename)
            node_points.tofile(filepath)

            node_info = {
                "id": node_id,
                "file": filename,
                "count": len(node_points),
                "children": []
            }

            # Stop splitting
            if len(node_points) <= max_points_per_node or depth >= max_depth:
                return node_info

            # Split cube into 8 subcubes
            mid = (mins + maxs) / 2

            for i in range(8):
                # Create mask for this octant
                x_mask = (xyz_points[:,0] >= mid[0]) if (i & 1) else (xyz_points[:,0] < mid[0])
                y_mask = (xyz_points[:,1] >= mid[1]) if (i & 2) else (xyz_points[:,1] < mid[1])
                z_mask = (xyz_points[:,2] >= mid[2]) if (i & 4) else (xyz_points[:,2] < mid[2])
                
                mask = x_mask & y_mask & z_mask
                child_indices = node_indices[mask]
                child_xyz = xyz_points[mask]
                
                if len(child_indices) > 0:
                    # Calculate new bounds for this child
                    child_mins = np.array([
                        mid[0] if (i & 1) else mins[0],
                        mid[1] if (i & 2) else mins[1],
                        mid[2] if (i & 4) else mins[2]
                    ])
                    
                    child_maxs = np.array([
                        maxs[0] if (i & 1) else mid[0],
                        maxs[1] if (i & 2) else mid[1],
                        maxs[2] if (i & 4) else mid[2]
                    ])
                    
                    child_id = f"{node_id}_{i}"
                    child_info = recurse(child_indices, child_xyz, child_mins, child_maxs, depth+1, child_id)
                    if child_info:
                        node_info["children"].append(child_info)

            return node_info

        # Start with all indices
        all_indices = np.arange(len(points))
        manifest = recurse(all_indices, xyz, mins, maxs, depth=0, node_id="root")

        # Save manifest
        with open(os.path.join(output_dir, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2)

        print(f"✅ Octree built. Manifest saved at {output_dir}/manifest.json")
        return manifest
        
    except Exception as e:
        print(f"❌ Error building octree: {e}")
        raise

def main():
    parser = argparse.ArgumentParser(description="Process Gaussian Splatting data through inspection, normalization, and octree building")
    parser.add_argument("input_ply", help="Input PLY file path")
    parser.add_argument("--output_npy", default="points.npy", help="Output NPY file path (default: points.npy)")
    parser.add_argument("--octree_dir", default="octree_bins", help="Output directory for octree (default: octree_bins)")
    parser.add_argument("--max_points", type=int, default=10000, help="Maximum points per octree node (default: 10000)")
    parser.add_argument("--max_depth", type=int, default=6, help="Maximum octree depth (default: 6)")
    parser.add_argument("--skip_inspect", action="store_true", help="Skip the inspection step")
    parser.add_argument("--skip_normalize", action="store_true", help="Skip the normalization step")
    
    args = parser.parse_args()
    
    # Validate input file exists
    if not os.path.exists(args.input_ply):
        print(f"❌ Error: Input file '{args.input_ply}' does not exist")
        return
    
    normalized_data = None
    
    try:
        # Step 1: Inspection
        if not args.skip_inspect:
            print("🔍 Inspecting PLY file...")
            points_data, min_bounds, max_bounds = inspect_ply(args.input_ply)
            print()
        
        # Step 2: Normalization
        if not args.skip_normalize:
            print("🔄 Normalizing and quantizing...")
            normalized_data = normalize_and_quantize(args.input_ply, args.output_npy)
            print()
        else:
            # Load existing normalized data
            if os.path.exists(args.output_npy):
                print(f"📂 Loading existing normalized data from {args.output_npy}")
                normalized_data = np.load(args.output_npy)
                print(f"Loaded {len(normalized_data)} points")
                print()
            else:
                print(f"❌ Error: File {args.output_npy} does not exist. Cannot skip normalization.")
                return
        
        # Step 3: Octree building
        print("🌳 Building octree structure...")
        build_octree(normalized_data, 
                     max_points_per_node=args.max_points, 
                     max_depth=args.max_depth, 
                     output_dir=args.octree_dir)
        
        print("\n✅ All processing steps completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Processing failed: {e}")
        return

if __name__ == "__main__":
    main()
