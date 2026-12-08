function paper_plot_style(ax)
%PAPER_PLOT_STYLE Apply the common Section 5 axes style.

if nargin < 1 || isempty(ax)
    ax = gca;
end

% A global LaTeX text default also affects MATLAB toolbar and dialog text
% (for example, the Chinese label "Save As").  Restore the factory default;
% mathematical labels that need LaTeX set their interpreter locally.
set(groot,'defaultTextInterpreter','remove');

grid(ax,'on');
set(ax,'LineWidth',3,'FontSize',30,'FontName','Times', ...
    'Box','on','GridLineStyle','-', ...
    'XMinorGrid','off','YMinorGrid','off', ...
    'XMinorTick','off','YMinorTick','off', ...
    'LabelFontSizeMultiplier',1,'TitleFontSizeMultiplier',1);
end
