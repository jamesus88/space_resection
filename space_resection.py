import numpy as np
import matplotlib.pyplot as plt
import argparse
import pandas as pd

def center_coords(points2d, width, height):
    '''
    Takes in 2d camera points and the image shape and centers points,
    flipping the y-axis as well.
    '''
    translated = points2d - np.array([width, height]) / 2 # recenter
    translated[:, 1] *= -1 # vertical reflection
    return translated 


def construct_M(omega, phi, kappa):
    '''
    Constructs the 3 x 3 rotation matrix M from Omega-Phi-Kappa convention.
    Angles must be in radians.
    M is a change of basis matrix from object to camera coordinates.
    '''
    M = np.array([
        [
            np.cos(phi) * np.cos(kappa), 
            np.sin(omega) * np.sin(phi) * np.cos(kappa) + np.cos(omega) * np.sin(kappa),
            -np.cos(omega) * np.sin(phi) * np.cos(kappa) + np.sin(omega) * np.sin(kappa)
        ],
        [
            -np.cos(phi) * np.sin(kappa),
            -np.sin(omega) * np.sin(phi) * np.sin(kappa) + np.cos(omega) * np.cos(kappa),
            np.cos(omega) * np.sin(phi) * np.sin(kappa) + np.sin(omega) * np.cos(kappa)
        ],
        [
            np.sin(phi),
            -np.sin(omega) * np.cos(phi),
            np.cos(omega) * np.cos(phi)
        ]
    ])

    return M


def space_resection(points2d, points3d, f, initial_values, verbose = True):
    '''
    Constructs the gradient B (2n x 6) matrix from n 2d (centered) and corresponding 3d points, focal length f,
    and an initial guess for omega, phi, kappa, (rad) XL, YL, and ZL.
    Returns Delta gradient and the updated parameters omega, phi, kappa, XL, YL, and ZL.
    '''
    n = points2d.shape[0]

    DeltaXYZ = points3d - initial_values[3:]
    DeltaX = DeltaXYZ[:, 0]
    DeltaY = DeltaXYZ[:, 1]
    DeltaZ = DeltaXYZ[:, 2]

    omega, phi, kappa = initial_values[:3]
    M = construct_M(omega, phi, kappa)

    Q = np.sum(DeltaXYZ * np.array([M[2,0], M[2,1], M[2,2]]), axis=1)
    R = np.sum(DeltaXYZ * np.array([M[0,0], M[0,1], M[0,2]]), axis=1)
    S = np.sum(DeltaXYZ * np.array([M[1,0], M[1,1], M[1,2]]), axis=1)

    # find B for each point (vectorized)
    B11s = f / Q**2 * (R * (-M[2,2] * DeltaY + M[2,1] * DeltaZ) - Q * (-M[0,2] * DeltaY + M[0,1] * DeltaZ))
    B12s = f / Q**2 * (R * (np.cos(phi) * DeltaX + np.sin(omega) * np.sin(phi) * DeltaY - np.cos(omega) * np.sin(phi) * DeltaZ) + \
                    -Q * (-np.sin(phi) * np.cos(kappa) * DeltaX + np.sin(omega) * np.cos(phi) * np.cos(kappa) * DeltaY - np.cos(omega) * np.cos(phi) * np.cos(kappa) * DeltaZ))
    B13s = -f / Q * (M[1,0] * DeltaX + M[1,1] * DeltaY + M[1,2] * DeltaZ)
    B14s = f / Q**2 * (R * M[2,0] - Q * M[0,0])
    B15s = f / Q**2 * (R * M[2,1] - Q * M[0,1])
    B16s = f / Q**2 * (R * M[2,2] - Q * M[0,2])

    B21s = f / Q**2 * (S * (-M[2,2] * DeltaY + M[2,1] * DeltaZ) - Q * (-M[1,2] * DeltaY + M[1,1] * DeltaZ))
    B22s = f / Q**2 * (S * (np.cos(phi) * DeltaX + np.sin(omega) * np.sin(phi) * DeltaY - np.cos(omega) * np.sin(phi) * DeltaZ) + \
                    -Q * (-np.sin(phi) * np.sin(kappa) * DeltaX - np.sin(omega) * np.cos(phi) * np.sin(kappa) * DeltaY + np.cos(omega) * np.cos(phi) * np.sin(kappa) * DeltaZ))
    B23s = f / Q * (M[0,0] * DeltaX + M[0,1] * DeltaY + M[0,2] * DeltaZ)
    B24s = f / Q**2 * (S * M[2,0] - Q * M[1,0])
    B25s = f / Q**2 * (S * M[2,1] - Q * M[1,1])
    B26s = f / Q**2 * (S * M[2,2] - Q * M[1,2])


    xa = points2d[:, 0]
    ya = points2d[:, 1]
    Js = xa + f * R / Q
    Ks = ya + f * S / Q

    B = np.zeros((2*n, 6))
    E = np.zeros((2*n, 1))

    for i in range(n):
        B[2*i, :] = np.array([B11s[i], B12s[i], B13s[i], -B14s[i], -B15s[i], -B16s[i]])
        B[2*i + 1, :] = np.array([B21s[i], B22s[i], B23s[i], -B24s[i], -B25s[i], -B26s[i]])
        E[2*i] = Js[i]
        E[2*i + 1] = Ks[i]

    D = (np.linalg.inv(B.T @ B) @ B.T @ E).flatten()
    updated_values = initial_values + D.T

    if verbose:
        print("\nDelta:\n", D)
        print("Updated parameters:\n", updated_values)
        print("Epsilon:\n", E.flatten())

    return D, updated_values


def plot_resection(points3d, final_values, scale = 50, angle=(20, 230), title=None):
    """
    Plots 3d points and estimated camera pose.

    :param ndarray points3d: n x 3 array of 3d object points.
    :param ndarray final_values: 1 x 6 array of exterior camera parameters.
    :param float scale: controls length of orientation vectors.
    :param (float, float) angle: elev and azim passed to matplotlib ax object.

    :return None:
    """
    fig = plt.figure(figsize=(10,10))
    ax = fig.add_subplot(projection='3d')
    ax.scatter(*points3d.T)
    ax.scatter(*final_values[3:])
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    if title: ax.set_title(title)

    M_new = construct_M(*final_values[:3]).T # M inverse goes from camera to object coords

    ax.quiver(*final_values[3:].T, *M_new[:, 0], length = scale, color="red")
    ax.quiver(*final_values[3:].T, *M_new[:, 1], length = scale, color="green")
    ax.quiver(*final_values[3:].T, *M_new[:, 2], length = scale, color = "blue")


    ax.view_init(*angle)
    plt.show()


def iterative_space_resection(points2d, points3d, f, initial_values, tol = 0.01, max_iter = 10, plot_scale=1, verbose=True, angle=(20, 230)):
    '''
    Iteratively runs space resection with proper parameters until either gradient norm is less than
    tol or the max iterations is reached. Returns the final estimations for omega, phi, kappa,
    XL, YL, and ZL.

    :param ndarray points2d: n x 2 array of 2d camera points (centered at (0,0) and y facing up).
    :param ndarray points3d: n x 3 array of 3d object points.
    :param float f: Camera focal length matching units of `points2d`.
    :param ndarray initial_values: 1 x 6 array of guesses for omega, phi, kappa, XL, YL, and ZL. Angles are in radians.
    :param (optional) float tol: stops iterations when norm of Delta gradient is below tol, defaults to 0.01.
    :param (optional) int max_iter: stops iterations after max_iter, defaults to 10.
    :param (optional) int plot_scale: passed to `space_resection` for plotting, defaults to 1.
    :param (optional) bool verbose: prints extra information, defaults to True.
    :param (optional) tuple (float, float) angle: elev and azim passed to matplotlib ax object.

    :returns ndarray: 1 x 6 array for updated omega, phi, kappa, XL, YL, and ZL.
    '''
    values = initial_values
    c = 0
    while True:
        c += 1
        if verbose: print("\n------------\nIteration:", c)
        D, values = space_resection(points2d, points3d, f, values, verbose)

        if c >= max_iter or np.linalg.norm(D) < tol:
            break

        if verbose: plot_resection(points3d, values, plot_scale, angle, title=f"Iteration {c}")

    # plot at end if not every iteration
    if not verbose: plot_resection(points3d, values, plot_scale, angle, title=f"Final convergence ({c} iterations)")

    return values


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("-i", "--input", default="input.csv", type=str,
        help="Input csv. First line should be <f>, second line should be guesses for '<omega>,<phi>,<kappa>,<XL>,<YL>,<ZL>'" + \
            ", followed by lines representing each point.\nIf centering/reflecting 2dpoints, include ', <img_w>, <img_h>'.\n" + \
        "Points should be of the form <x>, <y>, <X>, <Y>, <Z>."
    )
    parser.add_argument("-t", "--tol", default=0.01, type=float)
    parser.add_argument("-m", "--max-iter", default=10, type=int)
    parser.add_argument("-s", "--scale", default=1.0, type=float)
    parser.add_argument("-r", "--iterative", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("-v", "--verbose", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("-c", "--center", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("-a", "--angle", nargs=2, default=[20, 230], type=float)

    args = parser.parse_args()

    f, img_w, img_h = pd.read_csv(args.input, nrows=1, names=["f", "img_w", "img_h"], dtype=float).values.flatten()
    initial_values = pd.read_csv(args.input, skiprows=1, nrows=1, names=["omega", "phi", "kappa", "XL", "YL", "ZL"], dtype=float).values.flatten()

    df = pd.read_csv(args.input, skiprows=2, names=["x", "y", "X", "Y", "Z"], dtype=float)

    points2d = df[["x", "y"]].values
    points3d = df[["X", "Y", "Z"]].values

    if args.center:
        if np.isnan(img_w) or np.isnan(img_h):
            print("Error: centering 2d points requires image width and height passed in input file!")
            return -1
        
        points2d = center_coords(points2d, img_w, img_h)

    if args.iterative:
        values = iterative_space_resection(points2d, points3d, f, initial_values, args.tol, args.max_iter, args.scale, args.verbose, args.angle)
    else:
        D, values = space_resection(points2d, points3d, f, initial_values, args.verbose)


    if args.verbose:
        print("\n\n----------")
        print("f, width, height:\n", f, img_w, img_h)
        print("\n2dpoints:\n", points2d)
        print("\n3dpoints:\n", points3d)

        plt.scatter(*points2d.T)
        plt.title("2d points (centered)")
        plt.show()

    print("\nFINAL VALUES\n", values)

    return 0


""" Example input.csv (already centered, use --no-center)
2900, 2268, 4032 # f, img_w, img_h
1.57, -0.5, 0, -7, -10, 8 # omega, phi, kappa, XL, YL, ZL (radians for angles)
-366, 1016, 0, 0, 0 # x, y, X, Y, Z per point
1234, 596, 12.25, 0, 0
434, 116, 12.25, 8.5, 0
384, -804, 12.25, 9, 9 
-996, -874, 0, 9, 9 
-906, 346, 0, 8.5, 0 
"""


if __name__ == "__main__":
    main()