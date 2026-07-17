from .common_imports import *

def GaussSet(Gauss_Num=2, cuda=False):
    if Gauss_Num == 2:
        Gauss_Weight1D = [1, 1]
        Gauss_Point1D = [-1 / np.sqrt(3), 1 / np.sqrt(3)]

    elif Gauss_Num == 3:
        Gauss_Weight1D = [0.55555556, 0.88888889, 0.55555556]
        Gauss_Point1D = [-0.7745966, 0, 0.7745966]

    elif Gauss_Num == 4:
        Gauss_Weight1D = [0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538]
        Gauss_Point1D = [-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526]

    elif Gauss_Num == 6:  # double checked, 16 digits
        Gauss_Weight1D = [0.1713244923791704, 0.3607615730481386, 0.4679139345726910,
                          0.4679139345726910, 0.3607615730481386, 0.1713244923791704]
        Gauss_Point1D = [-0.9324695142031521, -0.6612093864662645, -0.2386191860831969,
                         0.2386191860831969, 0.6612093864662645, 0.9324695142031521]

    elif Gauss_Num == 8:  # double checked, 20 digits
        Gauss_Weight1D = [0.10122853629037625915, 0.22238103445337447054, 0.31370664587788728733,
                          0.36268378337836198296,
                          0.36268378337836198296, 0.31370664587788728733, 0.22238103445337447054,
                          0.10122853629037625915]
        Gauss_Point1D = [-0.960289856497536231684, -0.796666477413626739592, -0.525532409916328985818,
                         -0.183434642495649804939,
                         0.183434642495649804939, 0.525532409916328985818, 0.796666477413626739592,
                         0.960289856497536231684]

    elif Gauss_Num == 10:
        Gauss_Weight1D = [0.0666713443086881, 0.1494513491505806, 0.2190863625159820, 0.2692667193099963,
                          0.2955242247147529,
                          0.2955242247147529, 0.2692667193099963, 0.2190863625159820, 0.1494513491505806,
                          0.0666713443086881]
        Gauss_Point1D = [-0.9739065285171717, -0.8650633666889845, -0.6794095682990244, -0.4333953941292472,
                         -0.1488743389816312,
                         0.1488743389816312, 0.4333953941292472, 0.6794095682990244, 0.8650633666889845,
                         0.9739065285171717]

    elif Gauss_Num == 20:
        Gauss_Weight1D = [0.017614007, 0.04060143, 0.062672048, 0.083276742, 0.10193012, 0.118194532, 0.131688638,
                          0.142096109, 0.149172986, 0.152753387, 0.152753387, 0.149172986, 0.142096109, 0.131688638,
                          0.118194532, 0.10193012, 0.083276742, 0.062672048, 0.04060143, 0.017614007]

        Gauss_Point1D = [-0.993128599, -0.963971927, -0.912234428, -0.839116972, -0.746331906, -0.636053681,
                         -0.510867002, -0.373706089, -0.227785851, -0.076526521, 0.076526521, 0.227785851,
                         0.373706089, 0.510867002, 0.636053681, 0.746331906, 0.839116972, 0.912234428, 0.963971927,
                         0.993128599]

    return Gauss_Weight1D, Gauss_Point1D

def get_quad_points(Gauss_Num, dim):
    """ Quadrature point and weight generator
    --- Inputs ---
    --- Outputs ---
    """
    Gauss_Weight1D, Gauss_Point1D = GaussSet(Gauss_Num)
    quad_points, quad_weights = [], []

    for ipoint, iweight in zip(Gauss_Point1D, Gauss_Weight1D):
        if dim == 1:
            quad_points.append([ipoint])
            quad_weights.append(iweight)
        else:
            for jpoint, jweight in zip(Gauss_Point1D, Gauss_Weight1D):
                if dim == 2:
                    quad_points.append([ipoint, jpoint])
                    quad_weights.append(iweight * jweight)
                else:  # dim == 3
                    for kpoint, kweight in zip(Gauss_Point1D, Gauss_Weight1D):
                        quad_points.append([ipoint, jpoint, kpoint])
                        quad_weights.append(iweight * jweight * kweight)

    quad_points = np.array(quad_points)  # (quad_degree*dim, dim)
    quad_weights = np.array(quad_weights)  # (quad_degree,)
    return quad_points, quad_weights
