using Documenter
using EcologicalInterfaces

DocMeta.setdocmeta!(EcologicalInterfaces,
                    :DocTestSetup,
                    :(using EcologicalInterfaces);
                    recursive=true)

has_commit = success(pipeline(`git -C $(@__DIR__) rev-parse HEAD`; stderr=devnull,
                              stdout=devnull))
remote_kw = if has_commit
    (; repo=Remotes.GitHub("ecorecipes", "EcologicalInterfaces.jl"))
else
    (; remotes=nothing)
end

makedocs(;
         remote_kw...,
         modules=[EcologicalInterfaces],
         sitename="EcologicalInterfaces.jl",
         authors="Simon Frost",
         checkdocs=:exports,
         warnonly=false,
         format=Documenter.HTML(;
                                prettyurls=get(ENV, "CI", "false") == "true",
                                canonical="https://ecorecipes.github.io/EcologicalInterfaces.jl",
                                repolink="https://github.com/ecorecipes/EcologicalInterfaces.jl",
                                edit_link="main"),
         pages=["Home" => "index.md", "API Reference" => "api.md"])

"--no-deploy" in ARGS || deploydocs(;
                                    repo="github.com/ecorecipes/EcologicalInterfaces.jl.git",
                                    devbranch="main")
