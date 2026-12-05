# Saving figures with room above the titles. Plots places a subplot's title at the very top of the subplot, so a
# figure's outer margin does not separate the title from the edge of the page; a blank figure title of fixed height
# does. Used by the package (included in plotting.jl) and by every script that writes a figure:
#     include(joinpath(@__DIR__, "..", "src", "plotting", "save_figure.jl"))

"""Height in pixels of the blank strip `save_figure` adds above a figure (about 5 mm at the default 100 dpi)."""
const FIGURE_TOP_SPACE_PX = 20

"""
    save_figure(p, file)

Save plot `p` to `file` with a blank strip of `FIGURE_TOP_SPACE_PX` pixels above it. A figure that already has a
figure-level title (`plot_title`), or that was saved before, is saved unchanged.
"""
function save_figure(p, file)
    if Base.get(p.attr, :plot_title, "") == ""   # Base.get: some scripts define their own get
        h = p.attr[:size][2]
        Plots.plot!(p, plot_title=" ", plot_titlevspan=FIGURE_TOP_SPACE_PX / h, plot_titlefontsize=2)
    end
    Plots.savefig(p, file)
end
