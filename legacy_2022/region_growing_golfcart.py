from pylab import *
import time
import cv2


def find_region(region_points, img_rg):
    img_rg[region_points[0][0]][region_points[0][1]] = 255.0
    print('\nloop runs till region growing is complete')
    # print 'starting points',i,j
    count = 0
    x = [-1, 0, 1, -1, 1, -1, 0, 1]
    y = [-1, -1, -1, 0, 0, 1, 1, 1]

    while len(region_points) > 0:

        if count == 0:
            point = region_points.pop(0)
            i = point[0]
            j = point[1]
        # print('\nloop runs till length become zero:')
        # print('len',len(region_points))
        # print 'count',count
        val = arr[i][j]
        lt = val - 4
        ht = val + 4
        # print 'value of pixel',val
        for k in range(8):
            # print '\ncomparison val:',val, 'ht',ht,'lt',lt
            if img_rg[i + x[k]][j + y[k]] < 1:
                try:
                    if arr[i + x[k]][j + y[k]] > lt and arr[i + x[k]][j + y[k]] < ht:
                        # print((arr[i + x[k]][j + y[k]][0] - arr[i][j][0]) ^ 2 + (arr[i + x[k]][j + y[k]][1] - arr[i][j][1]) ^ 2 + (arr[i + x[k]][j + y[k]][2] - arr[i][j][2]) ^ 2)
                        # print('\nbelongs to region', arr[i + x[k]][j + y[k]])
                        img_rg[i + x[k]][j + y[k]] = arr[i + x[k]][j + y[k]]
                        p = [0, 0]
                        p[0] = i + x[k]
                        p[1] = j + y[k]
                        if p not in region_points:
                            if 0 < p[0] < rows and 0 < p[1] < columns:
                                ''' adding points to the region '''
                                region_points.append([i + x[k], j + y[k]])
                    else:
                        # print 'not part of region'
                        img_rg[i + x[k]][j + y[k]] = 0
                except IndexError:
                    continue

        # print '\npoints list',region_points
        try:
            point = region_points.pop(0)
        except IndexError:
            print("pop from empty list")
            break

        i = point[0]
        j = point[1]
        count = count + 1
    # find_region(point[0], point[1])
    return img_rg


def region_growing(original_img):
    # read image
    #original_img = cv2.imread('folder1/32.jpeg')
    ################
    kernel = np.array([[0,-1,0], [-1,5,-1], [0,-1,0]])
    original_img = cv2.filter2D(original_img, -1, kernel)
    cv2.imshow("filter",original_img)
    cv2.waitKey(0)

    #################

    #original_img = cv2.cv2.medianBlur(original_img, 5)

    # resize image to 1/2
    print(original_img.shape)
    dim = (int(original_img.shape[1] / 5), int(original_img.shape[0] / 5))
    im = cv2.resize(original_img, dim, interpolation=cv2.INTER_AREA)

    ###########################################################
    # convert image to HSV format
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)

    # adjustments for shadow and reflections
    hsv[:, :, 0] = cv2.normalize(hsv[:, :, 0], None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    hsv[:, :, 1] = cv2.normalize(hsv[:, :, 1], None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    hsv[:, :, 2] = cv2.normalize(hsv[:, :, 2], None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)

    dim = hsv.shape
    for x in range(0, dim[0]):
        for y in range(0, dim[1]):
            if 240 < hsv[x, y, 0] <= 255 or 0 <= hsv[x, y, 0] < 10:
                hsv[x, y, 0] = 255
            if hsv[x, y, 1] < 40:
                hsv[x, y, 0] = 0
            if hsv[x, y, 2] < 30 or hsv[x, y, 2] > 230:
                hsv[x, y, 0] = 0
            ### if raining comment else uncomment
            if 165 < im[x, y, 0] <= 255 and 165 < im[x, y, 1] <= 255 and 165 < im[x, y, 2] <= 255:
                hsv[x,y,2] = 255
    ###########################################################
    # convert to grayscale
    im = cv2.cvtColor(hsv, cv2.COLOR_BGR2GRAY)

    ############
    # kernel = np.array([[1,0.5,-1], [1,0.5,-1], [1,0.5,-1]])
    # im = cv2.filter2D(im, -1, kernel)
    ###############


    arr = np.asarray(im)
    rows, columns = np.shape(arr)

    img_rg = np.zeros((rows + 1, columns + 1))

    start_time = time.time()

    for column_offsets in [0, 20, -20, 40, -40, 60, -60]:
        # pseed = plt.ginput(1)
        pseed = [[int((columns + column_offsets) / 2), int(rows - 20)]]
        # print pseed[0][0],pseed[0][1]
        x = int(pseed[0][1])
        y = int(pseed[0][0])

        while img_rg[x][y] < 1:
            region_points = [[x, y]]
            img_rg = find_region(region_points, img_rg)

    print("time elapsed: {:.2f}s".format(time.time() - start_time))

    img_rg = img_rg.astype('float32')
    img_rg = cv2.medianBlur(img_rg, 5)
    img_rg = cv2.medianBlur(img_rg, 5)

    # overlay on image
    original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
    img_rg = np.uint8(img_rg)
    org_dim = original_img.shape
    img_rg = cv2.resize(img_rg, (org_dim[1], org_dim[0]), interpolation=cv2.INTER_AREA)
    alpha = 0.2
    cv2.addWeighted(original_img, alpha, img_rg, 1 - alpha, 0, img_rg)

    # cv2.imshow("output", img_rg)
    #
    # cv2.waitKey(0)
    #
    # # closing all open windows
    # cv2.destroyAllWindows()

    return img_rg