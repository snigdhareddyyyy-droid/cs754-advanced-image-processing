function save_figure(fig, folder, name)
%SAVE_FIGURE  Write a figure to folder/name.png on a white background.
    if ~isfolder(folder)
        mkdir(folder);
    end
    if exist('theme', 'file')
        theme(fig, 'light');     % R2025a and later may default to dark
    end
    bars = findall(fig, 'Type', 'axestoolbar');
    set(bars, 'Visible', 'off');  % keep the hover toolbar out of the image
    exportgraphics(fig, fullfile(folder, [name '.png']), ...
        'Resolution', 130, 'BackgroundColor', 'white');
end
