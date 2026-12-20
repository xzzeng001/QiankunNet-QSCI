root = fileparts(mfilename('fullpath'));
if isempty(root), root = pwd; end
highlightRanks = true;
exportFiles = true;

exc = readSeries(fullfile(root,'out_excitation.dat'));
ent = readSeries(fullfile(root,'out_entropy.dat'));
ranks = exc(:,1);
counts = exc(:,2);
orb = ent(:,1);
s = ent(:,2);
assert(sum(counts)>0,'Total configuration count must be positive.');
dE = readEnergyDifferences(fullfile(root,'pcluster_data.txt'));

font = 'Arial';
fsAxis = 11.5; fsLabel = 13.0; fsPanel = 15;
fsSmall = 10.0; fsValue = 10.5; fsMethod = 10.0;
blueA = [0.48 0.71 0.83];
blueStrong = [0.26 0.53 0.70];
green = [0.23 0.61 0.38];
greenEdge = [0.15 0.43 0.28];
greenStem = [0.78 0.87 0.81];
blueQSCI = [0.28 0.49 0.73];
redQK = [0.80 0.18 0.16];
ink = [0.16 0.16 0.16];
refGray = [0.48 0.48 0.48];
shade = [0.99 0.94 0.94];
barColors = [0.79 0.79 0.79; 0.68 0.68 0.68; 0.56 0.56 0.56; ...
    blueQSCI; redQK; 0.73 0.73 0.73; 0.63 0.63 0.63; ...
    0.53 0.53 0.53; 0.43 0.43 0.43; 0.30 0.30 0.30; 0.12 0.12 0.12];

fig = figure('Color','w','Units','centimeters', ...
    'Position',[2 2 31.75 21.08],'Renderer','painters', ...
    'InvertHardcopy','off','Name','Figure 4');
posA = [0.085 0.638 0.395 0.305];
posB = [0.580 0.638 0.395 0.305];
posC = [0.085 0.132 0.890 0.405];
axA = axes('Parent',fig,'Units','normalized','Position',posA);
axB = axes('Parent',fig,'Units','normalized','Position',posB);
axC = axes('Parent',fig,'Units','normalized','Position',posC);
for ax = [axA axB axC]
    hold(ax,'on');
    styleAxes(ax,font,fsAxis,ink);
end

ca = repmat(blueA,numel(ranks),1);
if highlightRanks
    selected = ismember(ranks,[7 8]);
    ca(selected,:) = repmat(blueStrong,nnz(selected),1);
end
ba = bar(axA,ranks,counts/1e6,0.89,'FaceColor','flat','EdgeColor','none');
ba.CData = ca;
xlim(axA,[min(ranks)-0.70 max(ranks)+0.70]);
ymaxA = max(8.4,1.12*max(counts/1e6));
ylim(axA,[0 ymaxA]);
xticks(axA,ranks); yticks(axA,0:2:floor(ymaxA));
xlabel(axA,'Excitation rank','FontSize',fsLabel);
ylabel(axA,'Configuration count (\times10^{6})','FontSize',fsLabel,'Interpreter','tex');

yRef = log(2);
xlim(axB,[min(orb)-0.5 max(orb)+0.5]);
ymaxB = max(0.80,1.10*max([s; yRef]));
ylim(axB,[0 ymaxB]);
for k = 1:numel(orb)
    plot(axB,[orb(k) orb(k)],[0 s(k)],'-','Color',greenStem,'LineWidth',0.60);
end
plot(axB,xlim(axB),[yRef yRef],'--','Color',refGray,'LineWidth',0.9);
scatter(axB,orb,s,34,'o','MarkerFaceColor',green, ...
    'MarkerEdgeColor',greenEdge,'LineWidth',0.55);
text(axB,min(orb)+0.65,yRef+0.035,'ln 2 = 0.693', ...
    'FontSize',fsSmall,'Color',ink,'VerticalAlignment','bottom','Interpreter','none');
xticks(axB,ceil(min(orb)/5)*5:5:max(orb));
yticks(axB,0:0.2:ymaxB+1e-8);
xlabel(axB,'Orbital index','FontSize',fsLabel);
ylabel(axB,'Single-orbital entropy','FontSize',fsLabel);

idxQK = 5;
x = [1 2 3 4.20 5.20 6.50 7.50 8.50 9.50 10.50 11.50];
xBounds = [0.45 12.05];
yminC = 3; ymaxC = max(1600,1.65*max(dE));
assert(all(dE>yminC),'Displayed difference falls below the log-axis base.');
set(axC,'YScale','log');
xlim(axC,xBounds); ylim(axC,[yminC ymaxC]);
patch(axC,xBounds([1 2 2 1]),[yminC yminC 20 20],shade, ...
    'EdgeColor','none','HandleVisibility','off');
bc = bar(axC,x,dE,0.65,'BaseValue',yminC,'FaceColor','flat','EdgeColor','none');
bc.CData = barColors;
for k = 1:numel(dE)
    if k == idxQK
        color = redQK;
        weight = 'bold';
    else
        color = ink;
        weight = 'normal';
    end
    if dE(k) >= 100
        val = sprintf('%.1f',dE(k));
    else
        val = sprintf('%.2f',dE(k));
    end
    text(axC,x(k),dE(k)*1.085,val,'FontSize',fsValue, ...
        'HorizontalAlignment','center','VerticalAlignment','bottom', ...
        'Color',color,'FontWeight',weight);
end
set(axC,'XTick',x,'XTickLabel',[],'XMinorTick','off', ...
    'YTick',[3 10 20 30 100 300 1000], ...
    'YTickLabel',{'3','10','20','30','100','300','1000'}, ...
    'YGrid','on','XGrid','off','YMinorGrid','off','GridAlpha',0.12);
ylabel(axC,'\DeltaE relative to DMRG extrapolation (mHa)', ...
    'FontSize',fsLabel,'Interpreter','tex');
labels = { {'SHCI','\epsilon = 10^{-4}'}, {'TrimCI','1000 dets'}, ...
    {'TrimCI+COO','6.4\times10^{7} dets'}, {'QSCI','Zuchongzhi 3.1'}, ...
    {'QiankunNet-','QSCI'}, {'DMRG','D = 1000'}, {'DMRG','D = 2000'}, ...
    {'DMRG','D = 3000'}, {'DMRG','D = 4000'}, {'DMRG','D = 5000'}, ...
    {'DMRG','D = 14000'} };
for k = 1:numel(x)
    xn = (x(k)-xBounds(1))/diff(xBounds);
    text(axC,xn,-0.037,labels{k},'Units','normalized','FontSize',fsMethod, ...
        'Interpreter','tex','HorizontalAlignment','center', ...
        'VerticalAlignment','top','Clipping','off','Color',ink);
end

panelLetter(fig,posA,'(a)',font,fsPanel,ink);
panelLetter(fig,posB,'(b)',font,fsPanel,ink);
panelLetter(fig,posC,'(c)',font,fsPanel,ink);
drawnow;
if exportFiles
    exportgraphics(fig,fullfile(root,'Figure4.png'),'Resolution',600);
    exportgraphics(fig,fullfile(root,'Figure4.pdf'),'ContentType','vector');
    savefig(fig,fullfile(root,'Figure4.fig'));
end

function data = readSeries(filename)
    % Read and sort two-column excitation or entropy data.
    data = readmatrix(filename,'FileType','text','NumHeaderLines',1);
    assert(~isempty(data) && size(data,2)==2 && all(isfinite(data(:))) && ...
        all(data(:,2)>=0),'Invalid data in %s.',filename);
    data = sortrows(data,1);
    assert(all(diff(data(:,1))>0),'Duplicate indices in %s.',filename);
end

function dE = readEnergyDifferences(filename)
    % Compute energy differences from the extrapolated DMRG energy in mHa.
    lines = readlines(filename,'Encoding','UTF-8');
    lines = regexprep(erase(lines,char(65279)),'\s+','');
    lines(lines=="") = [];
    lines = replace(lines,char(8722),'-');
    lines = replace(lines,char(65288),'(');
    lines = replace(lines,char(65289),')');
    assert(all(count(lines,":")==1),'Malformed energy row in %s.',filename);
    entries = split(lines,":");
    names = entries(:,1);
    energies = str2double(erase(entries(:,2),','));
    assert(all(isfinite(energies)),'Invalid energy in %s.',filename);
    assert(numel(unique(names))==numel(names),'Duplicate method in %s.',filename);

    keys = {'SHCI(epsilon=1e-4)', 'TrimCI(1000dets)', ...
        'TrimCI+COO(6.4*10^7dets)', 'QSCI(Zuchongzhi3.1)', ...
        'QiankunNet-QSCI', 'DMRG(D=1000)', 'DMRG(D=2000)', ...
        'DMRG(D=3000)', 'DMRG(D=4000)', 'DMRG(D=5000)', ...
        'DMRG(D=14000)'};
    [found,idx] = ismember(string(keys),names);
    assert(all(found),'Missing energy for %s.',strjoin(keys(~found),', '));
    ref = names == "DMRG(extrapolation)";
    assert(any(ref),'Missing DMRG extrapolation.');
    dE = 1000*(energies(idx) - energies(ref));
end

function styleAxes(ax,font,fs,ink)
    % Apply the shared axis style.
    set(ax,'Box','on','LineWidth',0.85,'FontName',font,'FontSize',fs, ...
        'XColor',ink,'YColor',ink,'TickDir','in','TickLength',[0.012 0.012], ...
        'Layer','top','XMinorTick','off','YMinorTick','off','Color','w');
end

function panelLetter(fig,pos,letter,font,fs,ink)
    % Place a panel label above the upper-left corner.
    annotation(fig,'textbox',[pos(1)-0.045 pos(2)+pos(4)+0.003 0.045 0.038], ...
        'String',letter,'LineStyle','none','Margin',0,'FontName',font, ...
        'FontSize',fs,'FontWeight','bold','Color',ink, ...
        'FitBoxToText','off','VerticalAlignment','bottom');
end
