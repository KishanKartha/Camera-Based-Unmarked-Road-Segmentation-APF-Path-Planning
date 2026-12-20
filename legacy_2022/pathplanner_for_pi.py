import numpy as np
import cv2 as cv
from matplotlib import pyplot as plt


# function to return topmost point of the road, ie goal coordinates
def destination(sampled_points):
    mid_x = 8
    for y in range(0, 10):
        if (mid_x, 0) in sampled_points:
            return (mid_x, 0)

        for x, i in enumerate([0, 1, 2, 3, 4, 5, 6, 7, 8]):
            if (mid_x - i, y) in sampled_points:
                return (mid_x - i, y)
            if (mid_x + i, y) in sampled_points:
                return (mid_x + i, y)


######################################
def add_goal(x, y, X, Y, s, r, loc):
    # Args:
    #   X =  2D array of the Points on X-axis
    #   Y =  2D array of the Points on Y-axis
    #   r = goal size (radius)
    #   loc = goal location (from destination())
    # Return :
    #   delx and dely
    #
    # This function is to add the goal and its potential field on the graph.

    delx = np.zeros_like(X)
    dely = np.zeros_like(Y)
    for i in range(len(y)):
        for j in range(len(x)):

            d = np.sqrt((loc[0] - X[i][j]) ** 2 + (loc[1] - Y[i][j]) ** 2)
            theta = np.arctan2(loc[1] - Y[i][j], loc[0] - X[i][j])
            if d < r:
                delx[i][j] = 3 * np.cos(theta)
                dely[i][j] = 3 * np.cos(theta)
            elif d > r + s:
                delx[i][j] = 2 * np.cos(theta)
                dely[i][j] = 2 * np.sin(theta)
            else:
                delx[i][j] = 5 * np.cos(theta)
                dely[i][j] = 5 * np.sin(theta)
    return delx, dely


def plot_graph(X, Y, delx, dely, obj, fig, ax, loc, r, i, color, start_goal):
    #   Args:
    #     X =  2D array of the Points on X-axis
    #     Y =  2D array of the Points on Y-axis
    #     delx = Usual meaning
    #     dely = Usual Meaninig
    #     obj = String to tell is the object on the map is Goal or the Obstacle
    #     fig = Matplotlib figure
    #     ax = Axis of the figure
    #     loc = Location of the object
    #     r = Size of the object
    #     i = Number of the Object
    #     color = coloer of the object
    #     start_goal = starting point of the robot, default = (0,0)
    #   Returns:
    #     ax = axis of the figure
    #   This function plot the quiver plot, draw the goal/ obstacle at the given location
    #   with given color and text.

    ax.quiver(X, Y, delx, dely)
    ax.add_patch(plt.Circle(loc, r, color=color))
    # ax.set_title(f'Robot path with {i} obstacles ')
    # ax.annotate(obj, xy=loc, fontsize=10, ha="center")
    return ax


def add_obstacle(x, y, X, Y, delx, dely, sampled_points, goal):
    #
    #   Args:
    #     X =  2D array of the Points on X-axis
    #     Y =  2D array of the Points on Y-axis
    #     delx = Usual meaning
    #     dely = Usual Meaninig
    #     goal = location of the goal
    #   Return:
    #     delx = Usual meaning
    #     dely = Usual Meaninig
    #     obstacle = location of the obstacle
    #     r = size of the obstacle
    #
    for obstacle in sampled_points:
        r = 1
        s = 2.5 * obstacle[1] / 8
        if obstacle[1] < 4:
            s = 0.5
            r = 0.5

        for i in range(len(y)):
            for j in range(len(x)):

                # d_goal = np.sqrt((goal[0]-X[i][j])**2 + ((goal[1]-Y[i][j]))**2)
                d_obstacle = np.sqrt((obstacle[0] - X[i][j]) ** 2 + ((obstacle[1]) - Y[i][j]) ** 2)

                # theta_goal= np.arctan2(goal[1] - Y[i][j], goal[0]  - X[i][j])
                theta_obstacle = np.arctan2((obstacle[1]) - Y[i][j], obstacle[0] - X[i][j])

                if d_obstacle < r:
                    delx[i][j] = -1 * (np.cos(theta_obstacle)) * 5 + 0
                    dely[i][j] = -1 * (np.cos(theta_obstacle)) * 5 + 0
                elif d_obstacle > r + s:
                    # delx[i][j] += 0 -(2 * 1 *np.cos(theta_obstacle))
                    # dely[i][j] += 0 - (2 * 1 *np.sin(theta_goal))
                    pass
                elif d_obstacle < r + s:
                    delx[i][j] += -3 * (s + r - d_obstacle) * np.cos(theta_obstacle)
                    dely[i][j] += -3 * (s + r - d_obstacle) * np.sin(theta_obstacle)

                    # if d_goal <r+s:
                #   if delx[i][j] != 0:
                #     delx[i][j]  += 50 * (s+3) *np.sin(theta)
                #     dely[i][j]  += 50 * (s+3) *np.sin(theta)
                #   else:
                #     delx[i][j] = 50 * (s+3) *np.cos(theta)
                #     dely[i][j] = 50 * (s+3) *np.sin(theta)
                # if d_goal>r+s:
                #   if delx[i][j] != 0:
                #     delx[i][j] += 50* s *np.cos(theta_goal)
                #     dely[i][j] += 50* s *np.sin(theta_goal)
                #   else:
                #     delx[i][j] = 50* s *np.cos(theta_goal)
                #     dely[i][j] = 50* s *np.sin(theta_goal)
                # if d_goal<r:
                #     delx[i][j] = 0
                #     dely[i][j] = 0

    return delx, dely, obstacle, r


def find_path(img):

    # import time

    # start_time = time.time()

    # my code here

    # img = cv.imread(r'front10.png', 0)
    edges = cv.Canny(img, 100, 200)

    # print dimensions
    print("dimensions of input segmented image - ", edges.shape)

    # resize image to 1/80
    dim = (int(edges.shape[1] / 80), int(edges.shape[0] / 80))
    resized = cv.resize(edges, dim, interpolation=cv.INTER_AREA)

    # get the road coordinates(index1 = y coordinate, index0 = x coordinate)
    indices = np.where(resized > [1])
    coordinates = zip(indices[1], indices[0])
    points = list(coordinates)

    sampled_points = points

    print("number of sample points =", len(points))

    x = np.arange(0, 16, 1)
    y = np.arange(0, 9, 1)
    # Goal is coordinates
    # goal = [points[0][0],len(y)-points[0][1]]
    goal = destination(sampled_points)
    goal_s = 4
    goal_r = 3

    # starting point
    seek_points = np.array([[round(len(x) / 2), 8]])
    X, Y = np.meshgrid(x, y)

    # delx, dely =add_goal(X, Y,goal_s, goal_r , goal)

    fig, ax = plt.subplots(figsize=(16, 9))  ##

    delx, dely = add_goal(x, y, X, Y, goal_s, goal_r, goal)

    # plot_graph(X, Y, delx, dely, 'Goal', fig, ax, goal, 1, 0, 'b', seek_points)

    delx, dely, loc, r = add_obstacle(x, y, X, Y, delx, dely, sampled_points, goal)
    # for obstacle in sampled_points[1:]:
    #    r = 0.25
    #    plot_graph(X, Y, delx, dely, 'Obstacle', fig, ax, (obstacle[0], obstacle[1]), r, len(sampled_points), 'm',
    #              seek_points)
    # ax.add_patch(plt.Circle(loc, 2, color='m'))

    ####
    # code to prevent the path from going in the opposite direction at the starting point.
    for i in range(16):
        if dely[-1][i] > 0:
            dely[-1][i] = 0
    ####

    ax.streamplot(X, Y, delx, dely, start_points=seek_points, linewidth=4, cmap='autu')
    ax.set_xlim([0, 16])
    ax.set_ylim([8, 0])
    ax.set_aspect("equal")
    # plt.show()

    # im = plt.imread("/content/front00.png")
    # dim = (int(im.shape[1]/80),int(im.shape[0]/80))
    # # perform the resizing
    im = cv.resize(img, dim, interpolation=cv.INTER_AREA)

    implot = plt.imshow(im)

    plt.streamplot(X, Y, delx, dely, start_points=seek_points, linewidth=5, cmap='autu')

    # print ("time elapsed: {:.2f}s".format(time.time() - start_time) )

    plt.show()
