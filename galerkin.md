
[Intro to FEA](https://www.youtube.com/playlist?list=PLu90K6-O5kAz8UiVw6FMvRw5uT0sv7YsY)

The whole idea is that if the weak form is zero for all test functions possible, then its strong form is also zero
That means that in the continuous case, these two are basically equivalent
What we do then is we use that to discretize
We create n test functions and an approximation for the function u using n degrees of freedom (which will be n constants that multiply as indices for those test functions as if the test funcs were the basis of a vec space and were find the vector that represents our distribution over the elements)
Then we solve so that the weak form is zero for all test functions
Then you find a way to interpolate between these test functions
If they are linear or the degree of derivatives is less than the one in the weak form
You can integrate by parts to get a smaller degree for derivatives
Then you choose the test functions, which will probably be the same degree (or even the same) as the interpolation (tent) functions
Both interpolations and test functions will likely be nth degree polynomial
Good solutions are e.g. interpolation functions bc the boundaries are zero and cancel out in integration
If the solution at the boundary is not specified, we have extra unknowns which will also need to be solved which will need test and interp functions





BCs

dirichlet (type 1): specifies exact value at boundary
neumann (type 2): specifies derivative (flux) of fn normal to boundary
robin (type 3): specifies linear combination of fns value and derivative
cauchy: specifies both value and derivative

symmetric: mirror elements
periodic: links two edges

Inlet/Outlet (CFD): Specific to fluid flow; an Inlet might prescribe velocity (Dirichlet), while an Outlet might prescribe static pressure.
Wall Conditions:

    No-Slip: Fluid "sticks" to the wall (velocity = 0).
    Slip: Fluid moves parallel to the wall but cannot pass through it.

Far-field: Used in external aerodynamics (like airflow around a plane) to represent ambient conditions very far from the object.
