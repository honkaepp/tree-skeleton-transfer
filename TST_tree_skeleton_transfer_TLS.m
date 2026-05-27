function TST_tree_skeleton_transfer_TLS(plot_id, cfg)
%TST_TREE_SKELETON_TRANSFER_TLS Transfer tree identity and semantic labels from skeletons to TLS point clouds
% 
%   TST_tree_skeleton_transfer_TLS(plot_id)
%   TST_tree_skeleton_transfer_TLS(plot_id, cfg)
%
%   Author: Eppu Honkanen, Tuomas Yrttimaa
%   Date:   2026
%   Purpose: 
%     Transfer individual tree segmentation and branch-order labeling from 
%     pre-computed tree skeletons (typically derived from Terrestrial laser scanning, 
%     (TLS) to a (TLS) point cloud of the same plot collected later or before.
%
%   Method overview:
%     1. Load tree skeletons (PLY files containing skeleton points with tree ID 
%        and branching order in Intensity and Red color channel, respectively).
%     2. Read the TLS point cloud in memory-efficient chunks.
%     3. For each chunk:
%          • Convert to local coordinates (origin shifted to plot center)
%          • Remove ground points (z > 0.2 m)
%          • Find nearest skeleton point using a KD-tree
%          • Assign tree ID and branch order
%          • Label points farther than 30 cm from any skeleton as a separate class
%     4. Write results chunk-wise and merge into a single segmented point cloud.
%
%   Input:
%     plot_id  : Numeric ID of the sample plot (e.g., 2033)
%     cfg      : (optional) configuration structure (see defaults below)
%
%   Output:
%     <resultsfolder>/<plot_id>_segmented_TLS.txt
%         Columns: x, y, z, tree_id, class
%         where class = 1 for stem/branch points inside skeleton, 
%                       0 or high value (+20) for points far from skeleton
%
%   Requirements:
%     MATLAB R2023b or newer, Parallel Computing Toolbox, pointCloud support
%
%   Reference:
%     This method is based on nearest-neighbor skeleton transfer as described in
%     [Yrttimaa et al., 2020; Raumonen et al., 2013; etc.]

% Start timing the entire process
tic;

%% ---------------------- DEFAULT CONFIGURATION -----------------------
if nargin < 2 || isempty(cfg)
    % ==== EDIT THESE PATHS ONLY =========================================
    cfg = struct(...
        'results_root',       'results', ...                     % Where results are saved
        'skeleton_folder',    fullfile('results', '2023_skeletons', '%s', 'skeletons'), ... % Folder containing tree_*_skeleton.ply
        'treelist_file',      fullfile('data', 'treelists', '2023', '%s_treelist_georef.csv'), ... % Path to tree list CSV
        'tls_pointcloud',     fullfile('data', 'pointclouds', '2024', '%s_pointcloud_georef.txt'), ... % Path to target TLS point cloud
        'output_suffix',      '_segmented_TLS.txt', ...
        'distance_threshold', 0.30, ...   % max distance (m) to skeleton to be accepted
        'ground_threshold',   0.20, ...   % remove points below this height (m)
        'chunk_size',         500000, ... % points per parallel chunk
        'max_workers',        [] ...      % empty → auto-detect
        );
    % =====================================================================
end

%% -------------------------- PATH SETUP ------------------------------
plot_str = num2str(plot_id);

resultsfolder   = fullfile(cfg.results_root, ['Plot_' plot_str]);
skeleton_dir    = sprintf(cfg.skeleton_folder, plot_str);
treelist_file   = sprintf(cfg.treelist_file, plot_str);
tls_file        = sprintf(cfg.tls_pointcloud, plot_str);
final_output    = fullfile(resultsfolder, [plot_str cfg.output_suffix]);

% Create directories
if ~isfolder(resultsfolder), mkdir(resultsfolder); end
chunk_dir = fullfile(resultsfolder, 'temp_chunks');
if ~isfolder(chunk_dir), mkdir(chunk_dir); end

fprintf('=== Skeleton transfer for plot %s ===\n', plot_str);
tic;

%% ----------------------- LOAD TREE LIST (for local origin) ----------
treelist = readtable(treelist_file, 'FileType','text');
localshift = [mean(treelist.x), mean(treelist.y), 0];
fprintf('Local coordinate shift: X=%.2f  Y=%.2f\n', localshift(1:2));

%% ----------------------- LOAD ALL SKELETONS -------------------------
fprintf('Loading skeletons from %s ...\n', skeleton_dir);

skeleton_pts  = [];  % local coordinates
skeleton_id   = [];
skeleton_order= [];

for i = 1:height(treelist)
    tid = treelist.tree_id(i);
    plyfile = fullfile(skeleton_dir, sprintf('tree_%d_skeleton.ply', tid));
    if isfile(plyfile)
        pc = pcread(plyfile);
        pts_local = pc.Location - localshift;
        skeleton_pts   = [skeleton_pts;   pts_local];
        skeleton_id    = [skeleton_id;    pc.Intensity];
        skeleton_order = [skeleton_order; double(pc.Color(:,1))];  % Red channel = branch order
    end
end

% Remove invalid entries
valid = skeleton_id > 0;
skeleton_pts   = skeleton_pts(valid,:);
skeleton_id    = skeleton_id(valid);
skeleton_order = skeleton_order(valid);

fprintf('Loaded %d skeleton points from %d trees.\n', ...
    size(skeleton_pts,1), numel(unique(skeleton_id)));

%% --------------------- PREPARE PARALLEL POOL ------------------------
if isempty(cfg.max_workers)
    pool = gcp('nocreate');
    if isempty(pool)
        pool = parpool(min(feature('numcores'), 16));
    end
else
    pool = gcp('nocreate');
    if isempty(pool) || pool.NumWorkers ~= cfg.max_workers
        if ~isempty(pool), delete(pool); end
        parpool(cfg.max_workers);
    end
end

%% ----------------------- PROCESS TLS POINT CLOUD --------------------
fid = fopen(tls_file, 'r');
if fid == -1, error('Cannot open TLS file: %s', tls_file); end

opts = detectImportOptions(tls_file);
delimiter = opts.Delimiter{1};
formatSpec = strtrim(repmat('%f ',1,numel(opts.VariableNames)));

futures = parallel.FevalFuture.empty;

while ~feof(fid)
    data = textscan(fid, formatSpec, cfg.chunk_size, ...
        'Delimiter', delimiter, 'CollectOutput', true);
    if isempty(data{1}), break; end
    chunk = data{1};
    
    % Wait if pool is full
    while numel(futures) >= pool.NumWorkers
        [finishedFutures,~] = wait(futures,'finished',0.5);
        futures(finishedFutures) = [];
    end
    
    futures(end+1) = parfeval(@process_chunk, 0, chunk, localshift, ...
        skeleton_pts, skeleton_id, skeleton_order, cfg, plot_id, chunk_dir);
end

wait(futures);
fclose(fid);

fprintf('All chunks processed (%.1f s).\n', toc);

%% --------------------------- MERGE RESULTS ---------------------------
files = dir(fullfile(chunk_dir, '*.txt'));
fidOut = fopen(final_output, 'w');
fprintf(fidOut, 'x,y,z,tree_id,class\n');  % header

for i = 1:numel(files)
    fname = fullfile(files(i).folder, files(i).name);
    fidIn = fopen(fname,'r');
    while ~feof(fidIn)
        block = fread(fidIn, 1e6, '*char').';
        fwrite(fidOut, block);
    end
    fclose(fidIn);
    delete(fname);
end
fclose(fidOut);
rmdir(chunk_dir);

fprintf('=== DONE ===\n');
fprintf('Segmented point cloud saved to:\n   %s\n', final_output);
fprintf('Total time: %.1f seconds\n', toc);

end % main function



%% ====================== PARALLEL CHUNK PROCESSING =====================
function process_chunk(chunk, localshift, skel_pts, skel_id, skel_ord, cfg, plot_id, chunk_dir)

% ---- Identify coordinate columns robustly --------------------------------
ncol = size(chunk,2);
stats = zeros(ncol,5);
for c = 1:ncol
    col = chunk(:,c);
    stats(c,1) = min(col);
    stats(c,2) = max(col);
    stats(c,3) = all(mod(col,1)==0);           % integer
    stats(c,4) = all(col>=0);
    stats(c,5) = any(mod(round(col*1000),10)~=0); % 3 decimals
end

isX = stats(:,1)>1e5  & stats(:,2)<1e7;   % typical X range
isY = stats(:,1)>5e6  & stats(:,2)<9e7;   % typical Y range
isZ = stats(:,5);                         % has decimals → likely Z or intensity
isH = stats(:,3) & stats(:,4) & ~stats(:,5); % integer non-negative → height above ground

xcol = find(isX); ycol = find(isY); zcol = find(isZ); hcol = find(isH);

% Reconstruct absolute height
if ~isempty(hcol)
    height = round(chunk(:,hcol) - chunk(:,zcol),2) + chunk(:,zcol);
else
    height = chunk(:,zcol);
end

pc_local = [chunk(:,xcol), chunk(:,ycol), height] - localshift;

% Remove ground
pc_local = pc_local(pc_local(:,3) > cfg.ground_threshold, :);
if isempty(pc_local), return; end

pc = pointCloud(pc_local);

% ---- Restrict skeleton to chunk vicinity (speed) -------------------------
hull = convhull(pc.Location(:,1:2));
border = polybuffer(polyshape(pc.Location(hull,1:2)), 2);  % 2 m buffer
in_chunk = inpolygon(skel_pts(:,1), skel_pts(:,2), border.Vertices(:,1), border.Vertices(:,2));

local_skel_pts = skel_pts(in_chunk,:);
local_skel_id  = skel_id(in_chunk);
local_skel_ord = skel_ord(in_chunk);

if isempty(local_skel_id)
    tree_lbl = zeros(pc.Count,1);
    class_lbl = zeros(pc.Count,1);
else
    tree = KDTreeSearcher(local_skel_pts);
    [idx, D] = knnsearch(tree, pc.Location);
    tree_lbl  = local_skel_id(idx);
    class_lbl = double(local_skel_ord(idx) == 0);   % 1 = stem/branch point
    
    % Points too far from any skeleton → special class
    class_lbl(D > cfg.distance_threshold) = max(class_lbl) + 20;
    
    % Final safety: only inside global skeleton convex hull
    skel_hull = polyshape(local_skel_pts(convhull(local_skel_pts(:,1:2)),1:2));
    inside = inpolygon(pc.Location(:,1), pc.Location(:,2), ...
                       skel_hull.Vertices(:,1), skel_hull.Vertices(:,2));
    tree_lbl(~inside) = 0;
end

% Back to global coordinates, rounded to mm
result = [round(pc.Location + localshift, 3), tree_lbl, class_lbl];

% Write temporary chunk
tempfile = fullfile(chunk_dir, sprintf('%d_chunk_%d.txt', plot_id, getCurrentTask().ID));
fid = fopen(tempfile,'w');
fprintf(fid, '%.3f,%.3f,%.3f,%d,%d\n', result');
fclose(fid);

end