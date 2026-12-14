using Gen, JSON3, Random

@gen function triangle(p, q, r)
    ab = @trace(categorical(p), :ab) - 1
    bc = @trace(categorical(q), :bc) - 1
    ac = @trace(categorical(r), :ac) - 1
    return mod(ab + bc - ac + 18, 36) - 18
end

Random.seed!(966)
file = joinpath(@__DIR__, "input.json")
isfile(file) || error("Run python3 demo.py --gen first.")
data = JSON3.read(read(file, String))
edges = Dict(string(k) => collect(Float64, p) for (k, p) in pairs(data.edges))
n = 60_000
for (name, exact) in pairs(data.exact)
    a, b, c = split(string(name), "")
    args = (edges[a*b], edges[b*c], edges[a*c])
    hits = count(_ -> abs(get_retval(Gen.simulate(triangle, args))) <= 2, 1:n)
    println(name, "   Gen ", round(hits/n, digits=4), "   exact ", round(exact, digits=4))
    @assert abs(hits/n - exact) < 0.012
end
