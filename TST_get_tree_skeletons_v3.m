function TST_get_tree_skeletons_v3(plot_ids, year, cfg)
%GENERATE_TREE_SKELETONS_FROM_QSM  Batch generation of dense tree skeletons from TreeQSM models
%
%   generate_tree_skeletons_from_qsm(plot_ids, year)
%   generate_tree_skeletons_from_qsm(plot_ids, year, cfg)
%
%   Fully automated pipeline to:
%     1. Read individual tree point clouds (one .txt file per tree)
%     2. Run statistical outlier removal (filtering.m from TreeQSM toolbox)
%     3. Reconstruct each tree using TreeQSM (treeqsm.m)
%     4. Convert each QSM cylinder model into a dense, colored skeleton point cloud
%     5. Save skeletons as PLY + combined text file for segmentation transfer
%
%   Designed for large-scale scientific studies requiring high-quality,
%   branch-order-aware tree skeletons from terrestrial laser scanning (TLS).
%
%   Input:
%       plot_ids : vector of numeric plot identifiers (e.g. [1001, 2033])
%       year     : acquisition year (used for folder naming only)
%       cfg      : (optional) configuration structure – see defaults below
%
%   Output:
%       For each plot:
%         results/<year>_skeletons/<plot_id>/skeletons/tree_<id>_skeleton.ply
%         results/<year>_skeletons/<plot_id>/photos/tree_<id>_skeleton.png
%         results/<year>_skeletons/<plot_id>/<plot_id>_skeletonpoints_<year>.txt
%
%   Dependencies (must be in ./dependencies/ or on MATLAB path):
%       TreeQSM toolbox (create_input.m, filtering.m, treeqsm.m)
%
%   Author: Eppu Honkanen, Tuomas Yrttimaa
%   Year:   2026
%   Reference: Suitable for studies using TreeQSM (Raumonen et al., 2013; Calders et al., 2020)
%

%% ================== DEFAULT CONFIGURATION (EDIT HERE) =================
if nargin < 3 || isempty(cfg)
    cfg = struct();
end

% Default paths – CHANGE THESE TO MATCH YOUR SYSTEM
def = struct(...
    'dependencies_path',   fullfile(pwd, 'dependencies'), ... % TreeQSM toolbox here
    'treelist_base',       fullfile('data', 'treelists'), ...
    'pointcloud_base',     fullfile('data', 'pointclouds'), ...
    'results_root',        'results', ...
    'tree_pc_pattern',     fullfile('%d', '%d', '%d - Tree %d.txt'), ... % plot/year/plot/tree
    'qsm_filename',        'QSM_tree_t%d_m1.mat', ...
    'skeleton_spacing_m',  0.02, ...
    'downsample_viz_m',    0.05, ...
    'max_workers',         [], ...   % empty → auto
    'skip_existing',       true ...
    );

cfg = merge_struct(def, cfg);

% Add dependencies to path
addpath(genpath(cfg.dependencies_path));

%% ====================== MAIN LOOP OVER PLOTS ==========================
results_root = fullfile(cfg.results_root, sprintf('%d_skeletons', year));

for idx = 1:numel(plot_ids)
    plot_id = plot_ids(idx);
    fprintf('\n=== Processing plot %d (year %d) ===\n', plot_id, year);
    
    resultsfolder = fullfile(results_root, num2str(plot_id));
    if ~isfolder(resultsfolder), mkdir(resultsfolder); end
    
    % Load treelist
    treelist_file = fullfile(cfg.treelist_base, num2str(year), ...
                            sprintf('%d_treelist_georef.csv', plot_id));
    if ~isfile(treelist_file)
        warning('Treelist not found: %s → skipping plot', treelist_file);
        continue;
    end
    treelist = readtable(treelist_file, 'FileType','text');
    
    % Local coordinate shift (prevents large coordinate overflow)
    localshift = [mean(treelist.x), mean(treelist.y), 0];
    
    tree_ids = treelist.tree_id;
    
    % Start parallel pool if needed
    if isempty(gcp('nocreate'))
        if isempty(cfg.max_workers)
            parpool('local');
        else
            parpool(cfg.max_workers);
        end
    end
    
    %% ================= PROCESS EACH TREE IN PARALLEL =================
    parfor i = 1:height(treelist)
        tree_id = tree_ids(i);
        
        % Skip if skeleton already exists
        ply_file = fullfile(resultsfolder, 'skeletons', sprintf('tree_%d_skeleton.ply', tree_id));
        if cfg.skip_existing && isfile(ply_file)
            continue;
        end
        
        % Load individual tree point cloud
        pc_file = fullfile(cfg.pointcloud_base, num2str(year), num2str(plot_id), ...
                          sprintf('%d - Tree %d.txt', plot_id, tree_id));
        if ~isfile(pc_file)
            warning('Tree point cloud missing: %s', pc_file);
            continue;
        end
        
        pc_data = readmatrix(pc_file);
        n_cols  = width(pc_data);
        
        % Reconstruct absolute height from relative Z + height column
        height_col = pc_data(:, end);
        z_col      = pc_data(:, 3);
        abs_height = round(height_col - z_col, 2) + z_col;
        pc_xyz     = [pc_data(:,1), pc_data(:,2), abs_height];
        
        % Convert to local coordinates
        pc_local   = pc_xyz - localshift;
        pc         = pointCloud(pc_local);
        
        % Statistical outlier removal (TreeQSM default)
        inputs = create_input;
        inputs.tree = tree_id;
        inputs.plot = false;
        inputs.savetxt = false;
        inputs.disp    = false;
        
        Pass = filtering(pc.Location, inputs);
        P    = pc.Location(Pass, :);
        
        try
            % Run TreeQSM reconstruction
            treeqsm(P, inputs, resultsfolder);
        catch ME
            warning('TreeQSM failed for tree %d in plot %d: %s', tree_id, plot_id, ME.message);
            continue;
        end
        
        % Convert QSM to dense skeleton (if model was created)
        qsm_file = fullfile(resultsfolder, 'results', sprintf(cfg.qsm_filename, tree_id));
        if isfile(qsm_file)
            TST_pc_tree_skeleton(tree_id, resultsfolder, localshift, pc);
        else
            warning('QSM file missing after reconstruction: tree %d, plot %d', tree_id, plot_id);
        end
    end
    
    %% =============== COMBINE ALL SKELETONS INTO ONE FILE ===============
    fprintf('Combining skeletons for plot %d...\n', plot_id);
    
    skeleton_pts = [];  skeleton_id = [];  skeleton_order = [];
    
    for i = 1:height(treelist)
        tree_id = tree_ids(i);
        ply_file = fullfile(resultsfolder, 'skeletons', sprintf('tree_%d_skeleton.ply', tree_id));
        if isfile(ply_file)
            skel = pcread(ply_file);
            pts_local = skel.Location - localshift;
            skeleton_pts   = [skeleton_pts;   pts_local];
            skeleton_id    = [skeleton_id;    skel.Intensity];
            skeleton_order = [skeleton_order; double(skel.Color(:,1))];
        end
    end
    
    % Save combined skeleton point set (global coordinates)
    combined = [skeleton_pts(:,1) + localshift(1), ...
                skeleton_pts(:,2) + localshift(2), ...
                skeleton_pts(:,3), skeleton_id, skeleton_order];
    combined(skeleton_id == 0, :) = [];  % remove possible artifacts
    
    out_file = fullfile(resultsfolder, sprintf('%d_skeletonpoints_%d.txt', plot_id, year));
    fid = fopen(out_file, 'w');
    fprintf(fid, 'x,y,h,tree_id,branch_order\n');
    fprintf(fid, '%.3f,%.3f,%.3f,%d,%d\n', combined');
    fclose(fid);
    
    fprintf('Plot %d completed → %d trees processed.\n', plot_id, nnz(skeleton_id>0));
end

fprintf('\n=== ALL PLOTS PROCESSED ===\n');
end



%% ====================== HELPER: MERGE STRUCTS =========================
function s = merge_struct(defaults, user)
    s = defaults;
    if ~isempty(user)
        fn = fieldnames(user);
        for i = 1:numel(fn)
            s.(fn{i}) = user.(fn{i});
        end
    end
end