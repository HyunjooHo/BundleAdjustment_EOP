%% EOP refinement using collinearity equations and least squares
clear; close all; clc;
format long g

%% Load input data
gcpTable = readtable('./data/bundle_inputs_demo.csv');

% Optional external EOP file
% This file is loaded for reference, but the current workflow estimates
% initial EOPs from ground control geometry unless the alternative block
% eopTable = readtable('bundle_inputs_eop.csv'); % X,Y,X,omg,phi,kappa

%% Convert table to cell array and group observations
D = table2cell(gcpTable);

img = unique(D(:,5));   % Unique image identifiers
gcp = unique(D(:,1));   % Unique ground control point identifiers

cnum = size(D,1);       % Number of image observations
inum = size(img,1);     % Number of images
gnum = size(gcp,1);     % Number of GCPs

% Count how many GCP observations belong to each image
gnumi = zeros(inum,1);
for j = 1:inum
    count = 0;
    for i = 1:cnum
        if char(D(i,5)) == char(img(j))
            count = count + 1;
        end
    end
    gnumi(j) = count;
end

% Store row ranges for each image
grow = zeros(inum,2);
grow(1,:) = [1, gnumi(1)];
for j = 2:inum
    grow(j,:) = [grow(j-1,2)+1, grow(j-1,2)+gnumi(j)];
end

%% Convert pixel coordinates to metric image coordinates
imgSize = [7952, 5304];     % [width, height] in pixels
onePx = 4.4e-6;             % Pixel size in meters

for i = 1:cnum
    % Convert from image pixel coordinates to centered metric coordinates
    D{i,8} = (D{i,6} - imgSize(1)/2) * onePx;
    D{i,9} = (imgSize(2)/2 - D{i,7}) * onePx;
end

%% Define fixed IOP values
canum = 1;                  % Number of cameras
f_init = 32.784e-3;         % Focal length in meters
f = f_init / onePx;         % Focal length in pixels

% Initial IOPs in meters: [xp, yp, c]
init_IOP = 1e-3 * [-0.094217, -0.033517, 32.784];

%% Estimate initial EOPs
% EOP order: [Xo, Yo, Zo, omega, phi, kappa]
init_EOP = [];

% -------------------------------------------------------------------------
% Optional: use externally measured initial EOP values instead of estimating
% them from GCP geometry
% -------------------------------------------------------------------------
% E1 = table2cell(eopTable);
% init_EOP = zeros(inum,6);
% for i = 1:inum
%     for j = 1:3
%         init_EOP(i,j) = E1{i,j+1};
%     end
%     for j = 4:6
%         init_EOP(i,j) = deg2rad(E1{i,j+1});
%     end
% end

% Estimate initial EOPs from GCP geometry
for j = 1:inum
    A1 = [];
    Y1 = [];
    i = grow(j,1);

    for k = 1:gnumi(j)
        XA = D{i,2}; YA = D{i,3}; hA = D{i,4};
        xa = D{i,8}; ya = D{i,9};

        if i < grow(j,2)
            XB = D{i+1,2}; YB = D{i+1,3}; hB = D{i+1,4};
            xb = D{i+1,8}; yb = D{i+1,9};
        else
            XB = D{i-1,2}; YB = D{i-1,3}; hB = D{i-1,4};
            xb = D{i-1,8}; yb = D{i-1,9};
        end

        syms H
        ABsq1 = (XB - XA)^2 + (YB - YA)^2;
        ABsq2 = (xb/init_IOP(3) * (H - hB) - xa/init_IOP(3) * (H - hA))^2 + ...
                (yb/init_IOP(3) * (H - hB) - ya/init_IOP(3) * (H - hA))^2;

        Ho = solve(ABsq2 - ABsq1 == 0, H);
        H1 = double(Ho(2));

        Xarb = xa * (H1 - hA) / init_IOP(3);
        Yarb = ya * (H1 - hA) / init_IOP(3);

        A1 = [A1;
              Xarb, -Yarb, 1, 0;
              Yarb,  Xarb, 0, 1];

        Y1 = [Y1; XA; YA];
        i = i + 1;
    end

    dX1 = inv(A1.' * A1) * A1.' * Y1;

    init_kap = atan(dX1(2) / dX1(1));
    if dX1(1) < 0
        if dX1(2) < 0
            init_kap = init_kap - pi;
        else
            init_kap = init_kap + pi;
        end
    end

    init_EOP = [init_EOP;
                dX1(3), dX1(4), H1, 0, 0, init_kap];
end

initial_EOP_deg = [init_EOP(:,1:3), rad2deg(init_EOP(:,4:6))]

%% Define collinearity equations symbolically
syms Xo Yo Zo omg phi kap xp yp c X Y Z

r11 = cos(phi) * cos(kap);
r12 = -cos(phi) * sin(kap);
r13 = sin(phi);

r21 = cos(omg) * sin(kap) + sin(omg) * sin(phi) * cos(kap);
r22 = cos(omg) * cos(kap) - sin(omg) * sin(phi) * sin(kap);
r23 = -sin(omg) * cos(phi);

r31 = sin(omg) * sin(kap) - cos(omg) * sin(phi) * cos(kap);
r32 = sin(omg) * cos(kap) + cos(omg) * sin(phi) * sin(kap);
r33 = cos(omg) * cos(phi);

Nx = r11 * (X - Xo) + r21 * (Y - Yo) + r31 * (Z - Zo);
Ny = r12 * (X - Xo) + r22 * (Y - Yo) + r32 * (Z - Zo);
De = r13 * (X - Xo) + r23 * (Y - Yo) + r33 * (Z - Zo);

x = xp - c * Nx / De;
y = yp - c * Ny / De;

% Jacobian with respect to [Xo, Yo, Zo, omega, phi, kappa, xp, yp, c, X, Y, Z]
Tay = jacobian([x y], [Xo Yo Zo omg phi kap xp yp c X Y Z]);

%% Perform iterative least-squares refinement of EOPs
Lim = 1e-6 * ones(inum * 6, 1);
m = 1;
it_EOP = init_EOP;

while true
    A2 = zeros(cnum * 2, inum * 6);
    Y2 = [];

    for j = 1:inum
        i = grow(j,1);

        for k = 1:gnumi(j)
            Tv = double(subs(Tay, ...
                [Xo Yo Zo omg phi kap xp yp c X Y Z], ...
                [it_EOP(j,:), init_IOP, D{i,2:4}]));

            Iv = double(subs([x y], ...
                [Xo Yo Zo omg phi kap xp yp c X Y Z], ...
                [it_EOP(j,:), init_IOP, D{i,2:4}]));

            row1 = 2*i - 1;
            row2 = 2*i;
            EOPcol1 = 6*j - 5;
            EOPcol2 = 6*j;

            A2(row1:row2, EOPcol1:EOPcol2) = Tv(:,1:6);
            Y2 = [Y2;
                  D{i,8} - Iv(1);
                  D{i,9} - Iv(2)];

            i = i + 1;
        end
    end

    dX2 = inv(A2.' * A2) * A2.' * Y2;

    if abs(dX2) < Lim
        break
    end

    it_EOP = it_EOP + reshape(dX2, 6, inum).';
    m = m + 1;
end

iteration_num = m;
EOP_deg = [it_EOP(:,1:3), rad2deg(it_EOP(:,4:6))]

%% Display summary
disp('Final EOPs in degrees:')
disp(array2table(EOP_deg, ...
    'VariableNames', {'Xo','Yo','Zo','Omega_deg','Phi_deg','Kappa_deg'}))