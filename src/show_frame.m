function show_frame(fig, fast, delay, saveGif, gifPath, first)
%SHOW_FRAME  Draw one animation frame, optionally append it to a GIF.
if fast, return; end
drawnow;
if saveGif
    try
        [A, map] = rgb2ind(frame2im(getframe(fig)), 256);
        if first
            imwrite(A, map, gifPath, 'gif', 'LoopCount', Inf, 'DelayTime', delay);
        else
            imwrite(A, map, gifPath, 'gif', 'WriteMode', 'append', 'DelayTime', delay);
        end
    catch err
        warning('GIF not written: %s', err.message);
    end
end
pause(delay);
end
