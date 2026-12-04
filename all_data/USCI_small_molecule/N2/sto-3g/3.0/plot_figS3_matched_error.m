%% QiankunNet convergence with equal-size SHCI and USCI-SHCI seeds (N2, 3.0 angstrom)
% Run this script from any directory. The input CSVs and PNG live beside it.
% The suffix in each QiankunNet curve name identifies the initial seed source.
% Plot |E - E_FCI| from full-sector energies at recorded variational checkpoints.
% The logarithmic iteration axis starts at update 1, after pretraining.

dataDir = fileparts(mfilename('fullpath'));
references = readtable(fullfile(dataDir, 'references.csv'), 'TextType', 'string');
fci = references.energy_Ha(references.method == "FCI");
assert(isscalar(fci) && isfinite(fci), 'Expected one finite FCI reference.');

seedSizes = [10 20];
arms = ["shci" "usci_shci"];  % Seed-source keys used in the CSV files
curveNames = ["QiankunNet-SHCI" "QiankunNet-USCI-SHCI"];
sourceColors = [237 177 32; 126 47 142] / 255;
lineStyles = {'-', '--'};
markerShapes = {'o', '^'};
% Stagger the markers so that the two curves from the same source stay legible.
markerUpdates = {[1 3 8 20 50 150 450 1250 2650], ...
                 [2 5 12 32 100 250 750 1800 3000]};
chemicalAccuracy = 1.6e-3;  % Hartree
xLimits = [1 3300];
yLimits = [5e-4 1];

fig = figure('Name', 'QiankunNet convergence with matched seeds', 'NumberTitle', 'off', ...
    'Color', 'white', 'Units', 'inches', 'Position', [1 1 6.8 5.1]);
ax = axes('Parent', fig, 'Position', [0.15 0.15 0.81 0.80], ...
    'FontName', 'Times New Roman', 'FontSize', 14, 'Color', 'white', ...
    'Box', 'on', 'Layer', 'top', 'LineWidth', 1.0, 'TickDir', 'in', ...
    'XScale', 'log', 'YScale', 'log', 'XLim', xLimits, 'YLim', yLimits, ...
    'XTick', [1 10 100 1000 3000], 'XTickLabel', {'1','10','100','1000','3000'}, ...
    'YTick', 10.^(-3:0), 'XMinorTick', 'on', 'YMinorTick', 'on', ...
    'XColor', [0.15 0.15 0.15], 'YColor', [0.15 0.15 0.15]);
hold(ax, 'on');
patch(ax, xLimits([1 2 2 1]), [yLimits(1) yLimits(1) chemicalAccuracy chemicalAccuracy], ...
    [212 208 200]/255, 'EdgeColor', 'none', 'HandleVisibility', 'off');
text(ax, 1.3, 7.4e-4, 'Chemical accuracy (1.6 mHa)', ...
    'FontName', 'Times New Roman', 'FontSize', 12, 'Color', [0.18 0.18 0.18]);

curveLines = gobjects(numel(seedSizes), numel(arms));
for k = 1:numel(seedSizes)
    K = seedSizes(k);
    records = readtable(fullfile(dataDir, sprintf('matched_K%d.csv', K)), ...
        'TextType', 'string');
    for a = 1:numel(arms)
        keep = records.K == K & records.arm == arms(a) & records.seed == 333 & ...
            records.phase == "variational" & records.iteration > 0 & ...
            isfinite(records.full_sector_energy_Ha);
        curve = sortrows(records(keep,:), 'iteration');
        updates = curve.iteration;
        errorHa = abs(curve.full_sector_energy_Ha - fci);
        assert(isequal(updates, [(1:50)'; (100:50:3000)']), ...
            'Unexpected checkpoint grid for %s, K = %d.', arms(a), K);
        assert(all(errorHa > 0) && all(abs(1000*errorHa - curve.full_sector_error_mHa) < 1e-6), ...
            'Full-sector energies and recorded errors disagree for %s, K = %d.', arms(a), K);

        color = sourceColors(a,:);
        markerFace = 'white';
        if k == 2
            markerFace = color;
        end
        [~, markerIndices] = min(abs(log(updates) - log(markerUpdates{k})), [], 1);
        curveLines(k,a) = plot(ax, updates, errorHa, 'Color', color, 'LineStyle', lineStyles{k}, ...
            'LineWidth', 2.3, 'Marker', markerShapes{k}, 'MarkerSize', 6, ...
            'MarkerIndices', unique(markerIndices), 'MarkerEdgeColor', color, ...
            'MarkerFaceColor', markerFace, ...
            'DisplayName', sprintf('%s (K = %d)', curveNames(a), K));
    end
end

xlabel(ax, 'Iteration', 'Interpreter', 'latex', 'FontSize', 16);
ylabel(ax, 'Absolute energy error (Ha)', 'Interpreter', 'latex', 'FontSize', 16);
legend(ax, curveLines(:), 'Location', 'northeast', 'Box', 'off', ...
    'FontName', 'Times New Roman', 'FontSize', 12, 'Interpreter', 'none');
exportgraphics(fig, fullfile(dataDir, 'FigS3_matched_error.png'), ...
    'Resolution', 300, 'BackgroundColor', 'white');
