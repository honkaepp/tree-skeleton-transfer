function TST_pc_tree_skeleton(tree_id, resultsfolder, localshift, pc)
%TST_PC_TREE_SKELETON Generate dense tree skeletons and visualization figures
%   Generates a dense point cloud skeleton from QSM cylinders and saves
%   visualizations as well as the skeleton PLY file.

    % Load the TreeQSM model
    load(fullfile(resultsfolder, 'results', sprintf('QSM_tree_t%d_m1.mat', tree_id)), 'QSM');
% Load the TreeQSM structure
    cylinders = QSM.cylinder; % Extract cylinder struct
% Extract key attributes
    startPoints = cylinders.start; % [x, y, z] start positions
    axisVectors = cylinders.axis; % Unit direction vectors
    lengths = cylinders.length; % Cylinder lengths
    branchOrder = double(cylinders.BranchOrder);
    endPoints = startPoints + axisVectors .* lengths;
    numCylinders = height(startPoints);
    startPoints = double(startPoints) + localshift;
    endPoints = double(endPoints) + localshift;
    branches = QSM.branch;
    numBranchOrder = unique(double(branches.order));
    cmap = jet(size(numBranchOrder,1));
%figure; hold on;axis equal;xlabel('X'); ylabel('Y'); zlabel('height [m]');
%title('Tree Skeleton with Colored Branch Orders');
    skeletonpc = [];
    colorvect = [];
    branchordervect = [];
    stepSize = 0.02;
% Loop through each cylinder
for j = 1:numCylinders
        startPoint = startPoints(j,:);
        endPoint = endPoints(j,:);
% Compute distance between start and end points
        segmentLength = norm(endPoint - startPoint);
% Determine number of points along the segment
        numPoints = floor(segmentLength / stepSize); % Ensures even spacing
% Generate points along the segment using linear interpolation
        t = linspace(0, 1, numPoints)'; % Normalized interpolation values
        newPoints = startPoint + t .* (endPoint - startPoint); % Interpolate points
% Append new points to the point cloud array
        branchord = branchOrder(j);
        color = cmap(numBranchOrder == branchord, :);
        skeletonpc = cat(1,skeletonpc, newPoints);
        colorvect = cat(1,colorvect,repmat(color,size(newPoints,1),1));
        branchordervect = cat(1,branchordervect,ones(size(newPoints,1),3).*branchord);
% Plot branch segment
%plot3([startPoint(1), endPoint(1)],[startPoint(2), endPoint(2)], [startPoint(3), endPoint(3)],'Color', color, 'LineWidth', 2);
end
% colormap(cmap); view(45,10); box on; grid on;
% cb = colorbar; % Show color scale
% clim([-0.5 max(numBranchOrder)+0.5]); % Set color limits
% a=get(cb); %gets properties of colorbar
% a = a.Position; %gets the positon and size of the color bar
% set(cb,'Position',[a(1)+0.12 a(2)+0.16 0.03 0.5])
%hold off;
%figure, pcshow(skeletonpc,colorvect);
    skeletonpc = pointCloud(skeletonpc);
    pc_test = pcdownsample(pc,'gridAverage',0.05);
    figure('visible','off'); pc_test=pointCloud(pc_test.Location + localshift);
    scatter3(pc_test.Location(:,1),pc_test.Location(:,2),pc_test.Location(:,3),2,"green")
    hold on;
    scatter3(skeletonpc.Location(:,1),skeletonpc.Location(:,2),skeletonpc.Location(:,3),8,"magenta")
    axis equal
    set(gca, 'Color', 'w'); set(gcf, 'Color', 'w','Position',[50 50 700 1000]); view(45,10)
    ax = gca; ax.XColor = 'k'; ax.YColor = 'k'; ax.ZColor = 'k'; ax.FontSize = 12;
    savedir_photos = fullfile(resultsfolder, 'photos');
    if ~isfolder(savedir_photos); mkdir(savedir_photos); end
    saveas(gcf, fullfile(savedir_photos, sprintf('tree_%d_skeleton.png', tree_id)));
    close(gcf); % Close figure to prevent memory leakage
    
    skeletonpc.Intensity = ones(skeletonpc.Count, 1) .* tree_id;
    skeletonpc.Color = uint8(branchordervect);
    
    savedir_skeletons = fullfile(resultsfolder, 'skeletons');
    if ~isfolder(savedir_skeletons); mkdir(savedir_skeletons); end
    pcwrite(skeletonpc, fullfile(savedir_skeletons, sprintf('tree_%d_skeleton.ply', tree_id)));
end